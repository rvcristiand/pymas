from pymas import Structure

# 8 m simply supported concrete beam under a uniform load of 20 kN/m
# units: kN and m
model = Structure('beam')  # active DOF: uy, rz

model.add_material('concrete', E=25e6)  # kN/m2
model.add_rectangular_section('0.3x0.6', dy=0.6, dz=0.3)  # dy is the depth

model.add_joint('A', x=0.0)
model.add_joint('B', x=8.0)

model.add_support('A', r_uy=True)
model.add_support('B', r_uy=True)

# bending about the local z-axis is the only stiffness a beam needs
model.add_frame('AB', 'A', 'B', 'concrete', '0.3x0.6', bending_z=True)

# loads added through the structure go to the 'default' load pattern;
# frame loads are in the local axes of the frame (local y = global y here)
model.add_distributed_load('AB', fy=-20.0)  # kN/m

model.run_analysis()

# shortcuts read the 'default' load pattern
print('R_A =', model.reactions['A'].fy)                  # wL/2 = 80 kN
print('M_max =', max(model.internal_forces['AB'].mz))  # wL^2/8 = 160 kN·m (a list)
print('rz_A =', model.displacements['A'].rz)
