# ==========================================================
# Windows detection
# ==========================================================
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


.PHONY: test hw-test sw-test data placeholder

# ==========================================================
# Testing
# ==========================================================
# Run all tests
test: hw-test sw-test

hw-test:
	cd hw && $(SBT) test

sw-test:
	cd sw && $(PYTHON) -m pytest


# =========================================================
# Data
# =========================================================
# Download datasets (make data ONLY=mnist for just MNIST)
data:
	cd sw && $(PYTHON) -m scripts.download_data $(if $(ONLY),--only $(ONLY))


# =========================================================
# Board generation
# =========================================================
placeholder:
	cd hw && $(SBT) "runMain PlaceholderGen"