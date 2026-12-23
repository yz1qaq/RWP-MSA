from qwen_cache5 import *

t = AutoTokenizer.from_pretrained(str(QROOT), local_files_only=True)
for w in [
    " negative",
    " neutral",
    " positive",
    " bad",
    " good",
    "\nSentiment (negative, neutral, positive):",
]:
    print(repr(w), t.encode(w, add_special_tokens=False))
