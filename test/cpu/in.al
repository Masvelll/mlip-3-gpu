# One 108-atom crystal large enough for a full CPU calibration per step.
units metal
atom_style atomic
lattice fcc 4.05
region box block 0 3 0 3 0 3
create_box 1 box
create_atoms 1 box
mass 1 26.9815
pair_style ${pair} load_from=${model}
pair_coeff * *
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
velocity all create 600 4928459 mom yes rot yes dist gaussian
fix int all nve
timestep 0.001
thermo 5
thermo_style custom step temp pe ke etotal pxx pyy pzz pxy pxz pyz
thermo_modify format float %.17g
run 5
write_dump all custom ${prefix}.initial id type x y z fx fy fz modify sort id format float %.17g
run 10 pre no
write_dump all custom ${prefix}.final id type x y z fx fy fz modify sort id format float %.17g
