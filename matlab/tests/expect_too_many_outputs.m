function expect_too_many_outputs(f, id)
% checks that calling f() with three outputs raises the error id
%
% expect_too_many_outputs(f, id)

try
    [~, ~, ~] = f();
catch err
    if ~strcmp(err.identifier, id)
        error('expect_too_many_outputs:WrongIdentifier', ...
              'expected error %s, but got %s: %s', id, err.identifier, ...
              err.message);
    end
    return;
end
error('expect_too_many_outputs:NoError', 'expected an error, but none was raised');
