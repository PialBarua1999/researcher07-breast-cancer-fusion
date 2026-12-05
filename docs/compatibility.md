# Runtime Compatibility and Verification Record

Target: Windows 11, CPython ==3.15.2, PyTorch ==2.15.0, AMD Ryzen 5, CPU-first, 64-bit.

Published evidence (checked 2026-12-05):
- CPython 3.15.2 official release: https://www.python.org/downloads/release/python-3152/
- PyTorch 2.15 supports CPython 3.11–3.15: https://pytorch.org/blog/pytorch-2-15-release-blog/
- `torch-2.15.0-cp315-cp315-win_amd64.whl` listed on PyPI: https://pypi.org/project/torch/2.15.0/

Published wheels do NOT prove runtime success on the user's specific machine. Installation, `torch` import, CPU automatic differentiation and full `pytest` suite must be run locally via `.venv\Scripts\python.exe -m researcher07 verify` and `.venv\Scripts\python.exe -m pytest -q`.

The generated code was evaluated in a separate container environment, **Python 3.13.5, torch 2.10.0+cpu**, which is NOT the strict approved user deployment environment. Such an engineering test establishes neither local Windows compatibility nor clinical efficacy. The packaging/CLI enforces exact versions when run by end users. See `verification/container_test_report.json` for the engineering test record, if supplied.
