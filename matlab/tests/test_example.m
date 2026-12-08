function tests = test_example
% tests that the example script runs, run by run_tests
tests = {@example_runs};
end


function example_runs
% runs the example with invisible figures, and closes the figures it creates
old_visible = get(0, 'DefaultFigureVisible');
set(0, 'DefaultFigureVisible', 'off');
restore_visible = onCleanup(@() set(0, 'DefaultFigureVisible', old_visible));
old_figures = double(findall(0, 'Type', 'figure'));
close_figures = onCleanup(@() close_new_figures(old_figures));
output = evalc('ddm_fpt_example');
assert(~isempty(strfind(output, 'ddm_rand_full, simulated')), ...
       'unexpected output: %s', output);
end


function close_new_figures(old_figures)
% closes all figures that are not in old_figures
figures = double(findall(0, 'Type', 'figure'));
close(figures(~ismember(figures, old_figures)));
end
