function tests = test_example
% tests that the example script runs, run by run_tests
tests = {@example_runs};
end


function example_runs
% runs the example with invisible figures, and closes the figure it creates
old_visible = get(0, 'DefaultFigureVisible');
set(0, 'DefaultFigureVisible', 'off');
restore_visible = onCleanup(@() set(0, 'DefaultFigureVisible', old_visible));
output = evalc('ddm_fpt_example');
close(gcf);
assert(~isempty(strfind(output, 'ddm_rand_full, simulated')), ...
       'unexpected output: %s', output);
end
