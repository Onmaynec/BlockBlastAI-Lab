"""Офлайн-оценка полного детектора на test, а не только размеченного цвета."""
from collections import Counter
from math import hypot

from .dataset import read_manifest, iter_frames
from .detector import analyze
from ..agent.state import frame_checks, trusted_queue, UnsafeState


def ratio(a,b):
    return a/b if b else None


def match_objects(expected, observed):
    """Максимальное взаимно-однозначное соответствие по геометрии, без знания уровня."""
    edges={}
    for i,truth in enumerate(expected):
        hits=[]
        for j,pred in enumerate(observed):
            d=hypot(truth["x"]-pred.x,truth["y"]-pred.y)
            r=truth["radius"]
            if d<=max(6.,.35*r) and abs(r-pred.radius)<=max(6.,.35*r):
                hits.append((d+abs(r-pred.radius),j))
        edges[i]=[j for _,j in sorted(hits)]
    matched={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in matched or augment(matched[j],seen):
                matched[j]=i
                return True
        return False
    for i in sorted(edges,key=lambda i:(len(edges[i]),i)):
        augment(i,set())
    return [(expected[i],observed[j]) for j,i in sorted(matched.items())]


class Metrics:
    def __init__(self):
        self.count=Counter()
        self.errors=Counter()
        self.confusion=Counter()
        self.bins=[[0,0,0.] for _ in range(10)]

    def add(self,truth,state,min_confidence):
        c=self.count;c["frames"]+=1
        self.confusion[(truth["screen"],state.screen)]+=1
        c["screen_correct"]+=truth["screen"]==state.screen
        pairs=match_objects(truth["fruits"],state.fruits)
        c["expected"]+=len(truth["fruits"]);c["predicted"]+=len(state.fruits)
        c["matched"]+=len(pairs)
        matches={id(pred):expected for expected,pred in pairs}
        for pred in state.fruits:
            expected=matches.get(id(pred))
            correct=expected is not None and expected["level"]==pred.level
            c["rank_correct"]+=correct
            index=min(9,max(0,int(pred.confidence*10)))
            self.bins[index][0]+=1
            self.bins[index][1]+=correct
            self.bins[index][2]+=pred.confidence
        for expected,pred in pairs:
            self.errors["center_px"]+=hypot(expected["x"]-pred.x,expected["y"]-pred.y)
            self.errors["radius_px"]+=abs(expected["radius"]-pred.radius)
        for key in ("score","record"):
            expected=truth[key];actual=getattr(state,key)
            c[key+"_exact"]+=expected==actual
            if expected is not None and actual is not None:
                c[key+"_numeric"]+=1
                self.errors[key]+=abs(expected-actual)
        current=truth["current"]
        current_correct=(current is None and state.current is None or
            current is not None and state.current is not None and
            current["level"]==state.current.level and bool(match_objects([current],[state.current])))
        c["current_exact"]+=current_correct
        expected=[obj["level"] for obj in truth["next_queue"]]
        actual=[obj.level for obj in state.next_queue]
        slot_matches=[t["level"]==p.level and bool(match_objects([t],[p]))
                      for t,p in zip(truth["next_queue"],state.next_queue)]
        c["queue_rank_exact"]+=expected==actual
        c["queue_exact"]+=len(expected)==len(actual) and all(slot_matches)
        c["queue_slots"]+=max(len(expected),len(actual))
        c["queue_correct_slots"]+=sum(slot_matches)
        try:
            frame_checks(state,min_confidence)
            allowed=True
        except UnsafeState:
            allowed=False
        safe=truth["safe_frame"]
        c["safe"]+=safe;c["unsafe"]+=not safe
        c["false_allow"]+=allowed and not safe
        c["false_block"]+=not allowed and safe
        prefix=[f.level for f in trusted_queue(state,min_confidence)]
        correct_position=(len(pairs)==len(truth["fruits"])==len(state.fruits) and
                          all(t["level"]==p.level for t,p in pairs) and current_correct and
                          truth["score"]==state.score and bool(prefix) and expected[:len(prefix)]==prefix and all(slot_matches[:len(prefix)]))
        c["recognition_mismatch_allow"]+=allowed and not correct_position
        c["allowed"]+=allowed

    def report(self):
        c=self.count
        bins=[{"range":[i/10,(i+1)/10],"count":n,"accuracy":ratio(correct,n),
               "mean_confidence":ratio(conf,n)} for i,(n,correct,conf) in enumerate(self.bins)]
        return {"counts":dict(c),"detection":{"precision":ratio(c["matched"],c["predicted"]),
                 "recall":ratio(c["matched"],c["expected"]),"rank_accuracy_matched":ratio(c["rank_correct"],c["matched"]),
                 "rank_precision":ratio(c["rank_correct"],c["predicted"]),"rank_recall":ratio(c["rank_correct"],c["expected"]),
                 "mean_center_error_px":ratio(self.errors["center_px"],c["matched"]),
                 "mean_radius_error_px":ratio(self.errors["radius_px"],c["matched"])},
                "confidence_bins":bins,
                "screen_accuracy":ratio(c["screen_correct"],c["frames"]),
                "screen_confusion":[{"expected":a,"observed":b,"count":n} for (a,b),n in sorted(self.confusion.items())],
                "ocr":{key:{"exact":ratio(c[key+"_exact"],c["frames"]),
                            "numeric_pairs":c[key+"_numeric"],"mae":ratio(self.errors[key],c[key+"_numeric"])}
                       for key in ("score","record")},
                "current_accuracy":ratio(c["current_exact"],c["frames"]),
                "queue":{"exact":ratio(c["queue_exact"],c["frames"]), "rank_exact":ratio(c["queue_rank_exact"],c["frames"]), "slot_accuracy":ratio(c["queue_correct_slots"],c["queue_slots"])},
                "frame_gate":{"false_allow":c["false_allow"],"false_block":c["false_block"],
                              "recognition_mismatch_allow":c["recognition_mismatch_allow"],
                              "recognition_mismatch_allow_rate":ratio(c["recognition_mismatch_allow"],c["allowed"]),
                              "false_allow_rate":ratio(c["false_allow"],c["unsafe"]),
                              "false_block_rate":ratio(c["false_block"],c["safe"])}}


def evaluate_manifest(path,model=None,min_confidence=.60):
    if not .60<=min_confidence<=1:
        raise ValueError("min-confidence должен быть от 0.60 до 1.")
    frames=read_manifest(path)
    metrics={}
    for frame,image in iter_frames(path,frames):
        if frame["split"]!="test":continue
        metrics.setdefault(frame["source"],Metrics()).add(frame,analyze(image,model),min_confidence)
    return {"schema_version":1,"split":"test","input_sent":False,
            "gate_scope":"single_frame_checks_only_not_physical_input",
            "min_confidence":min_confidence,
            "by_source":{key:value.report() for key,value in sorted(metrics.items())}}
