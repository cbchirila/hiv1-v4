"""Display-only progress; no scientific parameters or output files are changed."""
class Progress:
    def __init__(self, module, total):
        self.module, self.total, self.current = module, total, 0

    def start(self, label):
        if self.current >= self.total:
            raise RuntimeError("Progress plan exceeded")
        self.current += 1
        print(f"[PROGRESS] {self.module} | stage {self.current}/{self.total} | "
              f"remaining including current: {self.total-self.current+1} | "
              f"after current: {self.total-self.current} | {label}", flush=True)

    def finish(self):
        if self.current != self.total:
            raise RuntimeError("Progress plan is incomplete")
        print(f"[PROGRESS] {self.module} | completed {self.total}/{self.total} | remaining: 0", flush=True)
