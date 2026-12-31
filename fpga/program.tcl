# Program the first 7-series FPGA found over JTAG.
#   vivado -mode batch -nojournal -source program.tcl -tclargs <board>

set board [lindex $argv 0]
if {$board eq ""} { set board basys3 }
set fpga_dir [file dirname [file normalize [info script]]]
set bit "$fpga_dir/build/$board/top.bit"

if {![file exists $bit]} {
    puts "ERROR: $bit not found. Run 'make fpga BOARD=$board' first."
    exit 1
}

open_hw_manager
connect_hw_server
open_hw_target
set dev [lindex [get_hw_devices xc7*] 0]
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
close_hw_manager
puts "Programmed $dev with $bit"