"""Thư viện hệ thống mà các tệp mã máy trong exe đòi lúc nạp: thiếu một cái trên máy sạch là không chạy.
Trình điều khiển card (nvcuda, vulkan-1) không được nằm trong danh sách. Cần pefile (đi kèm PyInstaller).

  python imports.py <tệp .dll/.exe> ...
"""
import sys

import pefile

for path in sys.argv[1:]:
    image = pefile.PE(path)
    names = [entry.dll.decode() for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT")
             for entry in getattr(image, attr, [])]
    print(path.rsplit("\\", 1)[-1], sorted({n.lower() for n in names if not n.lower().startswith("api-ms-win-")}),
          "+ api-ms-win-*" if any(n.lower().startswith("api-ms-win-") for n in names) else "")
