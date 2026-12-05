"""Ошибки с понятными сообщениями и стабильными кодами CLI."""


class LabError(Exception):
    exit_code = 1


class ConfigError(LabError):
    exit_code = 2


class DeviceError(LabError):
    exit_code = 3


class CaptureError(LabError):
    exit_code = 4
