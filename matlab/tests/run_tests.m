function run_tests()
% runs all tests of the MATLAB / Octave interface
%
% run_tests
%
% Runs the tests in all test_*.m files in this folder, and raises an error if
% any of them fails. The MEX functions need to be compiled before running the
% tests (see ../README.md). The tests run in both MATLAB and GNU Octave, and
% can be called from any folder.
%
% Each test_*.m file returns a cell array of handles to its test functions,
% which raise an error if the test fails.
%
% Copyright (c) 2026 Jan Drugowitsch
% All rights reserved.
% See the file LICENSE for licensing information.

test_dir = fileparts(mfilename('fullpath'));
old_path = path;
restore_path = onCleanup(@() path(old_path));
addpath(test_dir);
addpath(fileparts(test_dir));

mex_names = {'ddm_fpt', 'ddm_fpt_full', 'ddm_rand_sym', 'ddm_rand_asym', ...
             'ddm_rand_full'};
for i = 1:numel(mex_names)
    if exist(mex_names{i}) ~= 3
        error('run_tests:NotCompiled', ...
              'MEX function %s not found; compile it first with build_mex', ...
              mex_names{i});
    end
end

test_files = dir(fullfile(test_dir, 'test_*.m'));
n_passed = 0;
failed = {};
for i = 1:numel(test_files)
    [~, file_name] = fileparts(test_files(i).name);
    tests = feval(file_name);
    for j = 1:numel(tests)
        test_name = [file_name, '/', strrep(func2str(tests{j}), '@', '')];
        try
            tests{j}();
            n_passed = n_passed + 1;
            fprintf('PASSED  %s\n', test_name);
        catch err
            failed{end + 1} = test_name;
            fprintf('FAILED  %s\n        %s\n', test_name, err.message);
        end
    end
end

fprintf('\n%d of %d tests passed\n', n_passed, n_passed + numel(failed));
if ~isempty(failed)
    error('run_tests:Failed', '%d tests failed: %s', numel(failed), ...
          strjoin(failed, ', '));
end
