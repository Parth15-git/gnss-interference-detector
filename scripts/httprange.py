"""Seekable read-only file over HTTP range requests (certificate checks on)."""

import truststore

truststore.inject_into_ssl()
import io, time, requests


class HttpFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache, self.bytes = url, block, 0, {}, 0
        self.s = requests.Session()
        r = self._get(0, 0)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, a, b):
        for k in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=90)
                if r.status_code == 206:
                    self.bytes += len(r.content)
                    return r
                if r.status_code == 200:
                    raise SystemExit("server ignores Range")
                wait = 15 if r.status_code == 429 else 3
            except requests.RequestException:
                wait = 5
            time.sleep(wait * (k + 1))
        raise IOError(f"range {a}-{b} failed")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = b""
        while n > 0:
            i = self.pos // self.block
            if i not in self.cache:
                if len(self.cache) > 8:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[i] = self._get(i * self.block, min((i + 1) * self.block, self.size) - 1).content
            o = self.pos - i * self.block
            c = self.cache[i][o : o + n]
            out += c
            self.pos += len(c)
            n -= len(c)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def zenodo(rec, name):
    from urllib.parse import quote

    return f"https://zenodo.org/api/records/{rec}/files/{quote(name)}/content"


class ConcatHttp(HttpFile):
    """Several remote parts (e.g. foo.part-aa, foo.part-ab) read as one file."""

    def __init__(self, urls, block=1 << 17):
        self.parts = [HttpFile(u, block) for u in urls]
        self.block, self.pos = block, 0
        self.size = sum(p.size for p in self.parts)

    @property
    def nbytes(self):
        return sum(p.bytes for p in self.parts)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        out, base = b"", 0
        for p in self.parts:
            while n > 0 and base <= self.pos < base + p.size:
                p.seek(self.pos - base)
                d = p.read(min(n, base + p.size - self.pos))
                out += d
                self.pos += len(d)
                n -= len(d)
            base += p.size
        return out
