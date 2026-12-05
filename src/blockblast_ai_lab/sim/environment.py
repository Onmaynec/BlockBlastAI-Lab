"""Детерминированная приближённая 2D-физика для обучения на объектах.

Это самостоятельная абстрактная среда, а не физический движок внешней игры.
Координаты нормированы по ширине; y направлена вниз.
"""
from dataclasses import asdict, dataclass
import math
import random


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    width: float = 1.0
    height: float = 1.18
    radii: tuple[float, ...] = (.031,.040,.051,.064,.079,.096,.116,.139,.166,.197,.233)
    spawn_levels: tuple[int, ...] = (1,2,3,4,5,6)
    queue_size: int = 5
    gravity: float = 3.6
    dt: float = .025
    restitution: float = .07
    damping: float = .96
    friction: float = .35
    solver_iterations: int = 6
    settle_ticks: int = 7
    max_ticks: int = 240
    max_turns: int = 160
    danger_height: float = .14
    max_bodies: int = 80

    def __post_init__(self):
        if not all(type(v) in (float,int) and math.isfinite(v) for v in (self.width,self.height,self.gravity,self.dt,self.restitution,self.damping,self.friction,self.danger_height)):
            raise ValueError("Параметры арены должны быть конечными числами.")
        if not .5<=self.width<=2 or not .6<=self.height<=3 or not 0<self.gravity<=10 or not .005<=self.dt<=.04:
            raise ValueError("Некорректные размеры или физические параметры арены.")
        if not 0<=self.restitution<=.5 or not .5<=self.damping<=1 or not 0<=self.friction<=1 or not 0<self.danger_height<self.height*.5:
            raise ValueError("Некорректные коэффициенты.")
        if not isinstance(self.radii,tuple) or not 2<=len(self.radii)<=20 or any(type(r) not in (int,float) or not math.isfinite(r) or not .012<=r<=min(self.width,self.height)*.24 for r in self.radii) or any(a>=b for a,b in zip(self.radii,self.radii[1:])):
            raise ValueError("Радиусы должны строго возрастать и помещаться в арену.")
        if not isinstance(self.spawn_levels,tuple) or not self.spawn_levels or any(type(l) is not int or not 1<=l<=len(self.radii) for l in self.spawn_levels):
            raise ValueError("Некорректные уровни генератора.")
        for value,lo,hi in ((self.queue_size,1,16),(self.solver_iterations,1,12),(self.settle_ticks,2,20),(self.max_ticks,30,1200),(self.max_turns,1,10000),(self.max_bodies,2,160)):
            if type(value) is not int or not lo<=value<=hi:
                raise ValueError("Целочисленный параметр вне допустимых границ.")
        if self.max_ticks<self.settle_ticks:
            raise ValueError("Недостаточный лимит физических тактов.")

    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,dict):
            raise ValueError("Некорректная конфигурация арены.")
        data=dict(value)
        try:
            for field in ("radii","spawn_levels"):
                data[field]=tuple(data[field])
            return cls(**data)
        except (KeyError,TypeError) as exc:
            raise ValueError("Некорректная конфигурация арены.") from exc


@dataclass(slots=True)
class Particle:
    id: int
    rank: int
    x: float
    y: float
    vx: float = 0.
    vy: float = 0.


class ParticleArena:
    """Один экземпляр; шаг — одно размещение и ограниченное ожидание покоя."""
    schema_version=1

    def __init__(self, config: ArenaConfig | None=None, seed: int=0):
        self.config=config or ArenaConfig()
        self.reset(seed)

    def reset(self,seed: int=0) -> dict:
        if type(seed) is not int or not 0<=seed<=2**63-1:
            raise ValueError("Seed должен быть целым числом от 0 до 2^63-1.")
        self.seed=seed
        self.rng=random.Random(seed)
        self.bodies=[]
        self.next_id=1
        self.turn=0
        self.score=0
        self.total_reward=0.
        self.terminated=False
        self.truncated=False
        self.reason=None
        self.current=self._sample()
        self.queue=[self._sample() for _ in range(self.config.queue_size)]
        return self.observe()

    def _sample(self):
        return self.rng.choice(self.config.spawn_levels)

    def radius(self,rank):
        return self.config.radii[rank-1]

    def _particle(self,rank,x,y,vx=0.,vy=0.):
        p=Particle(self.next_id,rank,x,y,vx,vy)
        self.next_id+=1
        return p

    def _walls(self,p):
        c=self.config
        r=self.radius(p.rank)
        if p.x<r:
            p.x=r
            if p.vx<0:p.vx=-p.vx*c.restitution
        if p.x>c.width-r:
            p.x=c.width-r
            if p.vx>0:p.vx=-p.vx*c.restitution
        if p.y>c.height-r:
            p.y=c.height-r
            if p.vy>0:p.vy=-p.vy*c.restitution
            p.vx*=1-c.friction
        if p.y<r:
            p.y=r
            if p.vy<0:p.vy=0.

    def occupancy(self):
        return sum(math.pi*self.radius(p.rank)**2 for p in self.bodies)/(self.config.width*self.config.height)

    def stack_height(self):
        return max((self.config.height-(p.y-self.radius(p.rank)) for p in self.bodies),default=0.)

    def max_penetration(self):
        return max((max(0.,self.radius(a.rank)+self.radius(b.rank)-math.hypot(a.x-b.x,a.y-b.y))
                    for i,a in enumerate(self.bodies) for b in self.bodies[i+1:]),default=0.)

    def observe(self):
        return {"source":"particle_arena","schema_version":1,
                "width":self.config.width,"height":self.config.height,
                "danger_y":self.config.danger_height,"current":self.current,
                "next_queue":list(self.queue),"turn":self.turn,"score":self.score,
                "terminated":self.terminated,"truncated":self.truncated,"reason":self.reason,
                "occupancy":self.occupancy(),"stack_height":self.stack_height(),"max_penetration":self.max_penetration(),
                "particles":[{**asdict(p),"radius":self.radius(p.rank)} for p in sorted(self.bodies,key=lambda x:x.id)]}

    def _tick(self,merges):
        c=self.config
        previous={p.id:(p.x,p.y) for p in self.bodies}
        limit=min(2.4,min(c.radii)*.8/c.dt)
        for p in self.bodies:
            p.vx*=c.damping
            p.vy=(p.vy+c.gravity*c.dt)*c.damping
            # Ограничение скорости для дискретного решателя контактов.
            speed=math.hypot(p.vx,p.vy)
            if speed>limit:
                p.vx*=limit/speed
                p.vy*=limit/speed
            p.x+=p.vx*c.dt
            p.y+=p.vy*c.dt
            self._walls(p)
        for _ in range(c.solver_iterations):
            joined=False
            for i,a in enumerate(self.bodies):
                ra=self.radius(a.rank)
                for j in range(i+1,len(self.bodies)):
                    b=self.bodies[j];rb=self.radius(b.rank)
                    dx=b.x-a.x;dy=b.y-a.y;rad=ra+rb
                    if abs(dx)>rad or abs(dy)>rad or dx*dx+dy*dy>rad*rad:
                        continue
                    if a.rank==b.rank and a.rank<len(c.radii):
                        # Одинаковые частицы (кроме максимального ранга) сливаются.
                        new=self._particle(a.rank+1,(a.x+b.x)/2,(a.y+b.y)/2,(a.vx+b.vx)/2,(a.vy+b.vy)/2)
                        self._walls(new)
                        points=2**a.rank
                        self.score+=points
                        merges.append({"parents":[a.id,b.id],"child":new.id,"rank":new.rank,"points":points})
                        self.bodies.pop(j);self.bodies.pop(i);self.bodies.append(new)
                        joined=True
                        break
                    d=math.hypot(dx,dy)
                    nx,ny=(dx/d,dy/d) if d>1e-10 else (1.,0.)
                    # Обратная масса пропорциональна 1/r²: крупные частицы тяжелее.
                    ia,ib=1/(ra*ra),1/(rb*rb);den=ia+ib
                    penetration=max(0.,rad-d-.0001)
                    a.x-=nx*penetration*ia/den;a.y-=ny*penetration*ia/den
                    b.x+=nx*penetration*ib/den;b.y+=ny*penetration*ib/den
                    rvx=b.vx-a.vx;rvy=b.vy-a.vy
                    approach=rvx*nx+rvy*ny
                    if approach<0:
                        impulse=-(1+c.restitution)*approach/den
                        tx,ty=-ny,nx
                        tangent=max(-c.friction*impulse,min(c.friction*impulse,-(rvx*tx+rvy*ty)/den))
                        ix=impulse*nx+tangent*tx;iy=impulse*ny+tangent*ty
                        a.vx-=ix*ia;a.vy-=iy*ia;b.vx+=ix*ib;b.vy+=iy*ib
                if joined:
                    break
            for p in self.bodies:
                self._walls(p)
        # Коррекция скорости по фактически разрешённому перемещению.
        # Без неё остаточные гравитационные импульсы в плотной укладке
        # способны ошибочно препятствовать подтверждению неподвижности.
        for p in self.bodies:
            if p.id in previous:
                ox,oy=previous[p.id]
                p.vx=.2*p.vx+.8*(p.x-ox)/c.dt
                p.vy=.2*p.vy+.8*(p.y-oy)/c.dt

    def step(self,action: float) -> dict:
        if self.terminated or self.truncated:
            raise ValueError("Партия завершена. Создайте новый эпизод.")
        if type(action) not in (int,float) or not math.isfinite(action) or not 0<=action<=1:
            raise ValueError("Действие — конечная горизонтальная координата от 0 до 1.")
        c=self.config;r=self.radius(self.current)
        x=r+float(action)*(c.width-2*r);y=r
        before_score=self.score;before_height=self.stack_height()
        before_count=len(self.bodies)
        self.turn+=1
        merges=[];ticks=0;quiet=0;settled=False
        if len(self.bodies)>=c.max_bodies or any(math.hypot(p.x-x,p.y-y)<(self.radius(p.rank)+r)*.97 for p in self.bodies):
            self.terminated=True;self.reason="spawn_blocked"
        else:
            self.bodies.append(self._particle(self.current,x,y))
            self.current=self.queue.pop(0)
            self.queue.append(self._sample())
            for ticks in range(1,c.max_ticks+1):
                old={p.id:(p.x,p.y) for p in self.bodies}
                self._tick(merges)
                # Оценка смещения за такт, а не остаточной скорости решателя.
                slow=len(old)==len(self.bodies) and all(p.id in old and math.hypot(p.x-old[p.id][0],p.y-old[p.id][1])<.0009 and math.hypot(p.vx,p.vy)<.12 for p in self.bodies)
                quiet=quiet+1 if slow else 0
                if quiet>=c.settle_ticks:
                    settled=True
                    for p in self.bodies:p.vx=p.vy=0.
                    break
            if not settled:
                self.truncated=True;self.reason="unsettled"
            elif any(p.y-self.radius(p.rank)<c.danger_height for p in self.bodies):
                self.terminated=True;self.reason="overflow"
        if not self.terminated and not self.truncated and self.turn>=c.max_turns:
            self.truncated=True;self.reason="turn_limit"
        delta=self.score-before_score
        parts={"merge_points":delta/16.,"height_change":2*(before_height-self.stack_height())/c.height,
               "placement_cost":-.025,"overflow_penalty":-3.0 if self.terminated else 0.,
               "unsettled_penalty":-.5 if self.reason=="unsettled" else 0.}
        reward=sum(parts.values())
        self.total_reward+=reward
        return {"schema_version":1,"action":float(action),"drop_x":x,"reward":reward,"reward_parts":parts,
                "score_delta":delta,"merges":merges,"ticks":ticks,"settled":settled,
                "before_count":before_count,"observation":self.observe(),
                "terminated":self.terminated,"truncated":self.truncated,"reason":self.reason}

    def snapshot(self):
        return {"schema_version":1,"engine":"particle_arena_v1","config":asdict(self.config),
                "seed":self.seed,"rng":self.rng.getstate(),"next_id":self.next_id,
                "turn":self.turn,"score":self.score,"total_reward":self.total_reward,
                "current":self.current,"queue":list(self.queue),"bodies":[asdict(p) for p in self.bodies],
                "terminated":self.terminated,"truncated":self.truncated,"reason":self.reason}

    @classmethod
    def from_snapshot(cls,snapshot):
        if not isinstance(snapshot,dict) or snapshot.get("schema_version")!=1 or snapshot.get("engine")!="particle_arena_v1":
            raise ValueError("Несовместимый снимок арены.")
        try:
            env=cls(ArenaConfig.from_dict(snapshot["config"]),snapshot["seed"])
            def integer(key,lo,hi):
                v=snapshot[key]
                if type(v) is not int or not lo<=v<=hi:raise ValueError("Некорректное поле: "+key)
                return v
            env.turn=integer("turn",0,env.config.max_turns)
            env.score=integer("score",0,2**63-1);env.next_id=integer("next_id",1,2**63-1)
            env.current=integer("current",1,len(env.config.radii))
            q=snapshot["queue"]
            if not isinstance(q,(list,tuple)) or len(q)!=env.config.queue_size or any(type(v) is not int or v not in env.config.spawn_levels for v in q) or env.current not in env.config.spawn_levels:
                raise ValueError("Некорректная очередь.")
            env.queue=list(q)
            reward=snapshot["total_reward"]
            if type(reward) not in (float,int) or not math.isfinite(reward):raise ValueError("Некорректная награда.")
            env.total_reward=float(reward)
            env.terminated=snapshot["terminated"];env.truncated=snapshot["truncated"];env.reason=snapshot["reason"]
            if type(env.terminated) is not bool or type(env.truncated) is not bool or env.terminated and env.truncated:
                raise ValueError("Некорректный статус.")
            expected=("spawn_blocked","overflow") if env.terminated else ("unsettled","turn_limit") if env.truncated else (None,)
            if env.reason not in expected or (env.turn>=env.config.max_turns and not (env.terminated or env.truncated)):
                raise ValueError("Некорректная причина завершения.")
            raw=snapshot["bodies"]
            if not isinstance(raw,list) or len(raw)>env.config.max_bodies:raise ValueError("Некорректные частицы.")
            identifiers=set()
            for item in raw:
                p=Particle(**item)
                if type(p.id) is not int or not 1<=p.id<env.next_id or p.id in identifiers or type(p.rank) is not int or not 1<=p.rank<=len(env.config.radii):
                    raise ValueError("Некорректный идентификатор или ранг.")
                if not all(type(v) in (float,int) and math.isfinite(v) for v in (p.x,p.y,p.vx,p.vy)):
                    raise ValueError("Неконечное положение/скорость.")
                r=env.radius(p.rank)
                if not r-1e-7<=p.x<=env.config.width-r+1e-7 or not r-1e-7<=p.y<=env.config.height-r+1e-7 or math.hypot(p.vx,p.vy)>10:
                    raise ValueError("Частица за границей арены.")
                identifiers.add(p.id);env.bodies.append(p)
            a,b,c=snapshot["rng"]
            if a!=3 or not isinstance(b,(tuple,list)) or len(b)!=625 or c is not None and (type(c) not in (int,float) or not math.isfinite(c)):
                raise ValueError("Некорректное состояние RNG.")
            env.rng.setstate((a,tuple(b),c))
            return env
        except (KeyError,TypeError,OverflowError,IndexError) as exc:
            raise ValueError("Повреждённый снимок арены.") from exc

    def restore(self,snapshot):
        restored=self.from_snapshot(snapshot)
        self.__dict__.update(restored.__dict__)
        return self.observe()
