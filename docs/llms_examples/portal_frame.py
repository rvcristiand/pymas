from pymas import Structure

# one-bay, one-story portal frame in the x-y plane (y vertical), fixed at the
# base, under two load patterns: dead load on the beam and wind at the top
# units: kN and m
model = Structure('plane_frame')  # active DOF: ux, uy, rz

model.add_material('concrete', E=25e6)  # kN/m2
model.add_rectangular_section('column', dy=0.40, dz=0.40)
model.add_rectangular_section('beam', dy=0.50, dz=0.30)

model.add_joint('A', x=0.0, y=0.0)
model.add_joint('B', x=0.0, y=4.0)
model.add_joint('C', x=6.0, y=4.0)
model.add_joint('D', x=6.0, y=0.0)

# a plane frame member needs axial stiffness and bending about local z
for name, j, k, section in [('col AB', 'A', 'B', 'column'),
                            ('beam BC', 'B', 'C', 'beam'),
                            ('col DC', 'D', 'C', 'column')]:
    model.add_frame(name, j, k, 'concrete', section,
                    axial=True, bending_z=True)

for joint in ('A', 'D'):
    model.add_support(joint, r_ux=True, r_uy=True, r_rz=True)

# named load patterns get their loads through the LoadPattern object
dead = model.add_load_pattern('dead')
dead.add_distributed_load('beam BC', fy=-25.0)  # kN/m, local y = global y

wind = model.add_load_pattern('wind')
wind.add_joint_point_load('B', fx=12.0)  # kN, joint loads are global

model.run_analysis()

for pattern in ('dead', 'wind'):
    results = model.results[pattern]
    print(pattern)
    for joint in ('A', 'D'):
        r = results.reactions[joint]
        print(f'  {joint}: fx={r.fx:8.2f} fy={r.fy:8.2f} mz={r.mz:8.2f}')
    print('  drift at B:', results.displacements['B'].ux)
    mz = results.frames['beam BC'].internal_forces.mz  # a list along the beam
    print(f'  beam mz: j={mz[0]:.2f} k={mz[-1]:.2f}')
