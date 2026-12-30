"""Print run parameters of every run (Section III, Runs and data); not printed in the paper."""
import json
import sys
from pathlib import Path
from _checks import Checks, rows, load
from text_values import scene_input

EXPECTED = [{'solver_structure': 'rfx, cavity $Q_\\mathrm{L}$ 2607', 'mesh_boundary': '0.5 uniform; box $24\\times23\\times10$; PEC', 'dt_ps': '0.953', 'times_reference': '$\\alpha T$~1--8; $16/\\alpha$', 'excitation': '$f_0$ 8\\,GHz, $b=\\sqrt2$, at the port', 'ports_monitors': '$E_z$ wire, 50\\,$\\Omega$, at (6, 7.5, 0), length 1.0; probes $E_z$ (18, 17, 5), $E_z$ (12, 11.5, 5), $H_y$ (22, 3, 8)'}, {'solver_structure': 'rfx, cavity $Q_\\mathrm{L}$ 5025', 'mesh_boundary': 'as above', 'dt_ps': '0.953', 'times_reference': '$\\alpha T$~1--8; $16/\\alpha$ of each wire length', 'excitation': 'as above', 'ports_monitors': 'as above, wire length 0.5; Table~\\ref{tab:stop} also 1.0, 1.5, 2.0, 2.5'}, {'solver_structure': 'rfx, patch', 'mesh_boundary': '2 in $x,y$; $z$ graded from 0.381 in the substrate to 2, ratio $\\le1.3$; $133\\times133\\times90$ cells with 8-cell CPML on every face', 'dt_ps': '1.210', 'times_reference': '$\\alpha T$~1--8; 42.1\\,ns', 'excitation': '$f_0$ 2.2\\,GHz, $b=1.2$', 'ports_monitors': '$E_z$ wire, 50\\,$\\Omega$, across the 1.524 substrate at the feed'}, {'solver_structure': 'rfx, notch filter', 'mesh_boundary': '0.127 uniform; $206\\times166\\times23$ cells; 8-cell CPML on the sides and top, PEC ground', 'dt_ps': '0.242', 'times_reference': '$\\alpha T$~1--8; 17.7\\,ns', 'excitation': '$f_0$ 3.5\\,GHz, $b=0.8$, at one port', 'ports_monitors': 'microstrip ports, 50\\,$\\Omega$, width 0.6 on a 0.254 substrate, at $x=2$ and 22'}, {'solver_structure': 'Meep, 2-D cavity $Q_\\mathrm{d}$ 300, 1000, 3000', 'mesh_boundary': '0.5 (resolution 2/mm); cell $24\\times23$; metallic cell walls', 'dt_ps': '0.834', 'times_reference': '$\\alpha T$~1--8; field decay $10^{-11}$; Table~\\ref{tab:stop} ($Q_\\mathrm{d}$ 3000): field-decay rule $10^{-3}$--$10^{-9}$, DFT rule $10^{-6}$--$10^{-11}$', 'excitation': 'Gaussian, width $0.3f$, $E_z$ point at $(-6,-4)$', 'ports_monitors': '$E_z$ point monitor at (5, 3)'}, {'solver_structure': 'Meep, 2-D cavity, mode $Q$ 3518 (adjoint)', 'mesh_boundary': 'as above', 'dt_ps': '0.834', 'times_reference': '$\\alpha T$~1--8; field decay $10^{-11}$, checked at $10^{-13}$', 'excitation': 'forward Gaussian at 6.09\\,GHz', 'ports_monitors': 'adjoint sources at the monitor'}, {'solver_structure': 'openEMS, cavity $Q_\\mathrm{L}$ 582', 'mesh_boundary': '0.5 uniform; box $24\\times23\\times10$; PEC', 'dt_ps': '1.428', 'times_reference': '$\\alpha T$~1--5; $9.50/\\alpha$; Table~\\ref{tab:stop}: EndCriteria $10^{-3}$--$10^{-6}$', 'excitation': '$f_0$ 8\\,GHz, $f_c$ 4\\,GHz', 'ports_monitors': 'lumped port, 50\\,$\\Omega$, from (6, 7.5, 0) to (6, 7.5, 1.5)'}, {'solver_structure': 'openEMS, patch', 'mesh_boundary': 'tutorial mesh, 103\\,635 cells; Mur boundaries', 'dt_ps': '1.080', 'times_reference': '$\\alpha T$~1.5--8; 44.9\\,ns ($\\ge16/\\alpha$)', 'excitation': '$f_0$ 2\\,GHz, $f_c$ 1\\,GHz', 'ports_monitors': 'lumped port, 50\\,$\\Omega$, at the tutorial feed, $x=-6$'}, {'solver_structure': 'rfx, single-pole filter $Q_\\mathrm{L}$ 2492', 'mesh_boundary': '0.5 uniform (final designs also 0.25, 1/6; Section V-C loops on 0.25); PEC', 'dt_ps': '0.953; 0.477, 0.318', 'times_reference': "loop $\\alpha T$~2.00--2.01 and 6.60--6.61; on 0.25, $\\alpha T$ 2 of the start design and 6.64 of the previous design's identified $\\alpha$ (held from the seventh), 80 iterations, $16/\\alpha$ at every tenth design; scan 1--6.6 from the run start; $\\ge16.47/\\alpha$", 'excitation': '$f_0$ 8\\,GHz, $b=\\sqrt2$, input port', 'ports_monitors': '$E_z$ wires, 50\\,$\\Omega$, length 0.5, input (6, 7.5, 0), output (18, 15.5, 0)'}, {'solver_structure': 'rfx, square two-pole', 'mesh_boundary': '0.5 uniform (final designs also 0.25, 0.167); box $24\\times24\\times10$; PEC', 'dt_ps': '0.953', 'times_reference': '$\\bar\\alpha T$ 1, 1.5, 2, 3, 6.6; $\\ge16/\\bar\\alpha$', 'excitation': '$f_0$ 8\\,GHz, $b=\\sqrt2$, input port', 'ports_monitors': '$E_z$ wires, 50\\,$\\Omega$, length 0.5, at (6, 12, 0) and (12, 18, 0)'}, {'solver_structure': 'rfx, circular two-pole', 'mesh_boundary': '0.5 uniform, $48\\times48\\times16$ cells; staircase PEC wall, radius 12, height 8', 'dt_ps': '0.953', 'times_reference': '$\\bar\\alpha T$ 1, 1.5, 2, 3, 4.6, 6.6 from the pulse peak; 24.4--24.7$/\\bar\\alpha$', 'excitation': '$f_0$ 10\\,GHz, $b=\\sqrt2$', 'ports_monitors': '$E_z$ wires, 50\\,$\\Omega$, $z$~0--0.5, at (6, 12) and (12, 18); probes $E_z$ (17, 9, 4), $E_z$ (8.5, 15.5, 4), $H_y$ (13, 3.5, 6)'}, {'solver_structure': 'openEMS, circular two-pole', 'mesh_boundary': 'the same cells and wall', 'dt_ps': '1.422', 'times_reference': 'as above; 25.1--25.5$/\\bar\\alpha$', 'excitation': '$f_0$ 10\\,GHz, $f_c$ 5\\,GHz', 'ports_monitors': 'lumped ports, 50\\,$\\Omega$, at the same places; same probes'}, {'solver_structure': 'Meep, circular two-pole', 'mesh_boundary': 'the same cells and wall; metallic cell boundary', 'dt_ps': '0.834', 'times_reference': 'as above; 35.5--36.0$/\\bar\\alpha$', 'excitation': "openEMS's pulse as a current on the port edge", 'ports_monitors': '50\\,$\\Omega$ conductance on one $E_z$ edge at each port; same probes'}]

def main():
    check=Checks()
    data=rows('run_parameters.csv')
    check.equal('row count',len(data),len(EXPECTED))
    print('run parameters of every run (Section III, Runs and data); not printed in the paper')
    print(' | '.join(EXPECTED[0]))
    for index,(row,expected) in enumerate(zip(data,EXPECTED),1):
        for name,value in expected.items():
            check.equal(f'row {index} {name}',row[name],value)
        print(' | '.join(row[k] for k in expected))
        for name,location in json.loads(row['set_in']).items():
            print(f'set_in row {index} {name}: {location}')
    print('Added cavities | dielectric Q | reference in TM110 decay times | wire length in mm')
    wire = 1000 * scene_input('PORT_EXTENT_M')
    for q, target in ((1000, '15.6'), (3000, '14.0')):
        reference = load(f'error_every_step/row_own_poles_Qd{q}_TM110.json')
        length = check.cell(f'TM110 reference at Qd {q}', reference['reference_slow_decay_times'], target)
        print(f"rfx | {q} | {length} | {wire:g}")
    print('Single-pole sweep | mesh in mm | designs | times | median spacing in ps')
    for mesh in ('0p5', '0p25', '0p167'):
        sweep = load(f'one_pole_dense/judge_{mesh}.json')
        print(f"rfx | {mesh.replace('p', '.')} | {sweep['designs']} | {sweep['times']} | {sweep['step_between_times_ps']:.6g}")
    return check.finish()

if __name__=='__main__':
    sys.exit(main())
