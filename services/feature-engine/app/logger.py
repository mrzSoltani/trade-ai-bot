import logging
def get_logger() -> logging.Logger:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    return logging.getLogger("feature-engine")

