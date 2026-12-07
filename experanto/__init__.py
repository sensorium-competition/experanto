def __getattr__(name):
    # Imported on first use, so that importing experanto stays cheap
    if name == "health_check":
        from .health import health_check

        return health_check
    raise AttributeError(f"module 'experanto' has no attribute {name!r}")
