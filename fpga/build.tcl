# Non-project Vivado build.
#   vivado -mode batch -nojournal -source build.tcl -tclargs <board>
# Reads hw/generated/<board>/*.sv, writes everything to fpga/build/<board>/.

set board [lindex $argv 0]
if {$board eq ""} { set board basys3 }

set parts [dict create \
    basys3 xc7a35tcpg236-1 \
    pynqz2 xc7z020clg400-1]
if {![dict exists $parts $board]} {
    puts "ERROR: unknown board '$board' (basys3 | pynqz2)"
    exit 1
}
set part [dict get $parts $board]

set fpga_dir [file dirname [file normalize [info script]]]
set root     [file normalize "$fpga_dir/.."]
set gen_dir  "$root/hw/generated/$board"
set out_dir  "$fpga_dir/build/$board"
file mkdir $out_dir

set sources [glob -nocomplain "$gen_dir/*.sv" "$gen_dir/*.v"]
if {[llength $sources] == 0} {
    puts "ERROR: no Verilog in $gen_dir. Run 'make verilog BOARD=$board' first."
    exit 1
}

read_verilog -sv $sources
read_xdc "$fpga_dir/constraints/$board.xdc"

# ENABLE_INITIAL_MEM_ activates CIRCT-emitted $readmemh blocks for WeightMem BRAM init.
synth_design -top Top -part $part -verilog_define ENABLE_INITIAL_MEM_
write_checkpoint -force "$out_dir/post_synth.dcp"

opt_design
place_design
route_design
write_checkpoint -force "$out_dir/post_route.dcp"

report_utilization                -file "$out_dir/utilization.rpt"
report_utilization -hierarchical  -file "$out_dir/utilization_hier.rpt"
report_timing_summary             -file "$out_dir/timing.rpt"
report_power                      -file "$out_dir/power.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "WNS: $wns ns"
if {$wns < 0} {
    puts "ERROR: timing not met (WNS = $wns ns). See $out_dir/timing.rpt"
    exit 1
}

write_bitstream -force "$out_dir/top.bit"
puts "Bitstream: $out_dir/top.bit"