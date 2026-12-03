import matplotlib.pyplot as plt

from pymas import Structure

# model and analyze a three-story, two-bay reinforced concrete plane frame in
# the x-y plane (y vertical) under dead loads; the members only resist
# bending about their local z-axis, so they are axially rigid: the columns
# do not shorten and the beams do not stretch; lengths in m and forces in kN

# create a model to analyze the frame (ux, uy and rz degrees of freedom
# activated)
model = Structure(type='plane_frame')

# add the concrete
model.add_material('concrete', E=25e6)  # kN/m2

# add the sections: 400x400 mm columns and 300x500 mm beams; dy is the depth
# along the local y-axis, the one that bends about the local z-axis
model.add_rectangular_section('column', dy=0.40, dz=0.40)
model.add_rectangular_section('beam', dy=0.50, dz=0.30)  # m

# geometry: two 6 m bays and three 3 m stories
bays = (0.0, 6.0, 12.0)
stories = (0.0, 3.0, 6.0, 9.0)  # m

# add joints, named by column line (A, B, C) and level (0 is the base)
for line, x in zip('ABC', bays):
    for level, y in enumerate(stories):
        model.add_joint(f'{line}{level}', x=x, y=y)

# add the columns, bottom to top, and the beams, left to right, with
# bending about the local z-axis only
for line in 'ABC':
    for level in range(1, len(stories)):
        model.add_frame(f'col {line}{level}', f'{line}{level - 1}',
                        f'{line}{level}', 'concrete', 'column',
                        bending_z=True)
for level in range(1, len(stories)):
    for left, right in ('AB', 'BC'):
        model.add_frame(f'beam {left}{right}{level}', f'{left}{level}',
                        f'{right}{level}', 'concrete', 'beam',
                        bending_z=True)

# add fixed supports at the base
for line in 'ABC':
    model.add_support(f'{line}0', r_ux=True, r_uy=True, r_rz=True)

# the members have no axial stiffness, so the joints of the stories must be
# held against translation, or the stiffness matrix is singular: the columns
# are axially rigid and fixed at the base (uy = 0), and the beams are axially
# rigid and the frame and its loads are symmetric, so the stories do not
# sway (ux = 0); only the rotations rz remain free. The vertical reactions
# at these joints are the axial forces the columns carry down to the base
for line in 'ABC':
    for level in range(1, len(stories)):
        model.add_support(f'{line}{level}', r_ux=True, r_uy=True)

# add the dead loads: 25 kN/m on the floor beams and 18 kN/m on the roof
dead = model.add_load_pattern('dead')
for level in range(1, len(stories)):
    w = 18.0 if level == len(stories) - 1 else 25.0  # kN/m
    for left, right in ('AB', 'BC'):
        dead.add_distributed_load(f'beam {left}{right}{level}', fy=-w)

# analyze the model
model.run_analysis()
model.export('plane_frame.json')

results = model.results['dead']

# print the rotations of the joints of the stories
print(f'{"joint":8}{"rz (rad)":>12}')
for joint, displacement in results.displacements.items():
    if not joint.endswith('0'):
        print(f'{joint:8}{displacement.rz:12.3e}')

# print the bending moments at the ends of the members
print(f'\n{"frame":12}{"mz j (kN·m)":>14}{"mz k (kN·m)":>14}')
for frame, frame_results in results.frames.items():
    mz = frame_results.internal_forces.mz
    print(f'{frame:12}{mz[0]:14.2f}{mz[-1]:14.2f}')

# print the moment reactions at the base
print(f'\n{"support":8}{"mz (kN·m)":>12}')
for line in 'ABC':
    print(f'{line + "0":8}{results.reactions[line + "0"].mz:12.2f}')

# plot the loads, the bending moment diagram and the deformed shape
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
results.plot_loads(ax=axes[0], reactions=False, frame_names=True)
results.plot_diagram('mz', ax=axes[1], labels=True)
results.plot_deformed(ax=axes[2])
fig.tight_layout()
fig.savefig('plane_frame.svg')
