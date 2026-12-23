"""List a remote zip's contents without downloading it: list_zip.py RECORD FILE"""

import sys, zipfile
from httprange import HttpFile, zenodo

f = HttpFile(zenodo(sys.argv[1], sys.argv[2]))
z = zipfile.ZipFile(f)
il = z.infolist()
print(len(il), "entries;", f.bytes / 1e6, "MB used")
for i in il if len(il) < 80 else il[:25] + il[:: max(1, len(il) // 50)]:
    print(i.filename, i.file_size, i.compress_size, i.compress_type)
