from pymas import Structure

# square-based pyramid truss (z vertical) with a load at the apex
# units: kN and m
model = Structure('space_truss')  # active DOF: ux, uy, uz

model.add_material('steel', E=200e6)  # kN/m2
model.add_section('bar', A=10e-4)  # m2; a truss only needs the area

model.add_joint('1', x=0.0, y=0.0, z=0.0)
model.add_joint('2', x=4.0, y=0.0, z=0.0)
model.add_joint('3', x=4.0, y=4.0, z=0.0)
model.add_joint('4', x=0.0, y=4.0, z=0.0)
model.add_joint('top', x=2.0, y=2.0, z=3.0)

# truss members only need axial stiffness
for base in ('1', '2', '3', '4'):
    model.add_frame(f'{base}-top', base, 'top', 'steel', 'bar', axial=True)
for j, k in [('1', '2'), ('2', '3'), ('3', '4'), ('4', '1')]:
    model.add_frame(f'{j}-{k}', j, k, 'steel', 'bar', axial=True)

# pin every base joint: a stable truss needs enough restraints
for base in ('1', '2', '3', '4'):
    model.add_support(base, r_ux=True, r_uy=True, r_uz=True)

model.add_joint_point_load('top', fz=-100.0, fx=10.0)  # kN, global axes

model.run_analysis()

print('apex displacement:', model.displacements['top'])
for name, forces in model.internal_forces.items():
    print(f'{name:8} N = {forces.fx[0]:8.2f} kN')  # + tension, - compression
