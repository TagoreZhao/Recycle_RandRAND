function equal=portfolio_key_equal(a,b)
%PORTFOLIO_KEY_EQUAL Compare numerical choices exactly, normalize text transport.
% jsondecode returns char while MATLAB config literals use string. The same
% text must not invalidate checkpoints or block manual comparison selection.
equal=isequaln(normalize_text(a),normalize_text(b));
end
function value=normalize_text(value)
if ischar(value)
    value=string(value);
elseif isstruct(value)
    fields=fieldnames(value);
    for j=1:numel(value)
        for k=1:numel(fields), value(j).(fields{k})=normalize_text(value(j).(fields{k})); end
    end
elseif iscell(value)
    for j=1:numel(value), value{j}=normalize_text(value{j}); end
end
end
