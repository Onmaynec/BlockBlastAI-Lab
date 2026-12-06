"""Ошибки с понятными сообщениями и стабильными кодами CLI."""


class LabError(Exception):
    exit_code = 1


class ConfigError(LabError):
    exit_code = 2


class DeviceError(LabError):
    exit_code = 3


class CaptureError(LabError):
    exit_code = 4


class RecoveryRequired(LabError):
    """Предыдущий ввод нельзя повторять без сверки."""
    exit_code = 8


class AdbCancelled(DeviceError):
    """Локальный клиент ADB остановлен; удалённый эффект может сохраниться."""


class AdbDeadline(DeviceError):
    """Истёк внешний лимит наблюдения."""
