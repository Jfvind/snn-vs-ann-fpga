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


BOARD ?= basys3
ACCEL ?= dummy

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
# Hardware
# =========================================================
# make verilog BOARD=pynqz2 ACCEL=dummy
verilog:
	cd hw && $(SBT) "runMain top.GenTop $(BOARD) $(ACCEL)"

fpga: verilog
	cd fpga && $(VIVADO) -mode batch -nojournal -log build/vivado_$(BOARD).log -source build.tcl -tclargs $(BOARD)

program:
	cd fpga && $(VIVADO) -mode batch -nojournal -nolog -source program.tcl -tclargs $(BOARD)


# =========================================================
# Report
# =========================================================
report-pdf:
	cd report && latexmk -pdf -outdir=build main.tex