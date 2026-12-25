## Clock: 100 MHz
set_property -dict { PACKAGE_PIN W5  IOSTANDARD LVCMOS33 } [get_ports clk]
create_clock -name sys_clk -period 10.000 [get_ports clk]

## Reset: center button (BTNC), active high
set_property -dict { PACKAGE_PIN U18 IOSTANDARD LVCMOS33 } [get_ports rstBtn]

## USB-UART
set_property -dict { PACKAGE_PIN B18 IOSTANDARD LVCMOS33 } [get_ports uartRx]
set_property -dict { PACKAGE_PIN A18 IOSTANDARD LVCMOS33 } [get_ports uartTx]

## LEDs LD0-LD3
set_property -dict { PACKAGE_PIN U16 IOSTANDARD LVCMOS33 } [get_ports {led[0]}]
set_property -dict { PACKAGE_PIN E19 IOSTANDARD LVCMOS33 } [get_ports {led[1]}]
set_property -dict { PACKAGE_PIN U19 IOSTANDARD LVCMOS33 } [get_ports {led[2]}]
set_property -dict { PACKAGE_PIN V19 IOSTANDARD LVCMOS33 } [get_ports {led[3]}]

## Asynchronous I/O
set_false_path -from [get_ports {rstBtn uartRx}]
set_false_path -to   [get_ports {uartTx led[*]}]

set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]