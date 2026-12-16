# ==========================================================
# Windows detection
# =========================================================
ifeq ($(OS),Windows_NT)
    VIVADO_DEFAULT := vivado.bat
    SBT_DEFAULT    := sbt.bat
    PYTHON_DEFAULT := python
else
    VIVADO_DEFAULT := vivado
    SBT_DEFAULT    := sbt
    PYTHON_DEFAULT := python3
endif
VIVADO ?= $(VIVADO_DEFAULT)
SBT    ?= $(SBT_DEFAULT)
PYTHON ?= $(PYTHON_DEFAULT)

.Phony: test placeholder

test:
	cd hw && $(SBT) test

placeholder:
	cd hw && $(SBT) "runMain placeholder.PlaceholderGen"