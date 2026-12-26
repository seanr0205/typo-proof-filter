"""A jailbreak and prompt-injection filter that still works when the text is misspelled on purpose."""
from .detect import NaiveBayes
from .filter import Filter, Verdict
from .repair import Repairer

__all__ = ["Filter", "Verdict", "NaiveBayes", "Repairer"]
__version__ = "0.1.0"
