"""An event loop whose clock jumps over waits, so scripted races finish at once."""

import asyncio


class _Jump:
    def __init__(self, inner, loop):
        self.inner, self.loop = inner, loop

    def select(self, timeout=None):
        events = self.inner.select(0)
        if not events and timeout is None:
            return self.inner.select(None)
        if not events and timeout > 0:
            self.loop.jumped += timeout
        return events

    def __getattr__(self, name):
        return getattr(self.inner, name)


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        self.jumped = 0.0
        super().__init__()
        self._selector = _Jump(self._selector, self)

    def time(self):
        return self.jumped


def run_virtual(coro):
    with asyncio.Runner(loop_factory=VirtualLoop) as runner:
        return runner.run(coro)
