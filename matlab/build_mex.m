function build_mex(varargin)
% compiles the MEX functions of the MATLAB / Octave interface
%
% build_mex
% build_mex(option1, option2, ...)
%
% Compiles the MEX functions ddm_fpt, ddm_fpt_full, ddm_rand_sym,
% ddm_rand_asym and ddm_rand_full in the folder of this file, in MATLAB or
% GNU Octave. Additional options are passed on to mex, e.g., build_mex('-g')
% compiles with debugging information. Requires MATLAB R2018a or later, and a
% C++ compiler that mex supports (see "mex -setup C++" in MATLAB). Can be
% called from any folder.
%
% Copyright (c) 2026 Jan Drugowitsch
% All rights reserved.
% See the file LICENSE for licensing information.

mex_dir = fileparts(mfilename('fullpath'));
lib_src = fullfile('..', 'src', 'ddm_fpt_lib.cpp');
names = {'ddm_fpt', 'ddm_fpt_full', 'ddm_rand_sym', 'ddm_rand_asym', ...
         'ddm_rand_full'};

% compile in folder of this file, such that MEX files are created there
old_dir = cd(mex_dir);
restore_dir = onCleanup(@() cd(old_dir));
for i = 1:numel(names)
    fprintf('Compiling %s\n', names{i});
    mex('-R2018a', varargin{:}, [names{i}, '.cpp'], lib_src);
end
