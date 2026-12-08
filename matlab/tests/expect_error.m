function expect_error(f, id)
% checks that calling f() raises an error
%
% expect_error(f[, id])
%
% Calls [~, ~] = f(), and raises an error if this call does not raise an
% error. If id is given, the raised error needs to have this identifier.

try
    [~, ~] = f();
catch err
    if nargin > 1 && ~strcmp(err.identifier, id)
        error('expect_error:WrongIdentifier', ...
              'expected error %s, but got %s: %s', id, err.identifier, ...
              err.message);
    end
    return;
end
error('expect_error:NoError', 'expected an error, but none was raised');
