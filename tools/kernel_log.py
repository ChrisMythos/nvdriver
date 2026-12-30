#!/usr/bin/env python3
"""Print the kernel log like dmesg, with the line MISSING wherever records are missing and with USERSPACE before the
text of each record that a program wrote to /dev/kmsg.

dmesg leaves the sequence numbers out, and goes on without a word when the kernel overwrites records that it has not
read yet. It does not say either who wrote a line. This is for a tool that concludes something from a line of the
driver, or from one that is not there. Needs root, like /dev/kmsg.
"""
from collections.abc import Iterator
import os
import re

MISSING = "kernel log records are missing here"
USERSPACE = "userspace: "
# Documentation/ABI/testing/dev-kmsg: "priority,sequence,microseconds,flags[,more];text", then lines with " key=value".
# The priority is 8 * facility + level, and only the kernel itself has facility 0.
RECORD = re.compile(rb"(\d+),(\d+),(\d+),[^,;\n]+(?:,[^;\n]*)?;([^\n]*)\n(?: [^\n]*\n)*")


def lines(fd: int) -> Iterator[str]:
    """The log from the oldest record to the newest one. `fd` is /dev/kmsg, opened with O_NONBLOCK."""
    after = None  # the sequence number that has to come next, if one is known
    while True:
        try:
            record = os.read(fd, 1 << 16)  # each read gives one record
            if not record:
                raise EOFError("/dev/kmsg does not end")
            fields = RECORD.fullmatch(record)
        except BlockingIOError:
            return
        except BrokenPipeError:  # the next record was overwritten, and the read after this goes on behind the gap
            fields = None
        if fields is None:
            after = None
            yield MISSING
            continue
        priority, sequence, time = (int(field) for field in fields.groups()[:3])
        if after not in (None, sequence):
            yield MISSING
        after = sequence + 1
        yield f"[{time // 10**6:5}.{time % 10**6:06}] {USERSPACE if priority >= 8 else ''}{fields[4].decode(errors='replace')}"


def main() -> None:
    for line in lines(os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)):
        print(line)


if __name__ == "__main__":
    main()
