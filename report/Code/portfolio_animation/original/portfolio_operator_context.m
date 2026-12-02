function [op,local,Aop,G]=portfolio_operator_context(out,id,cfg)
%PORTFOLIO_OPERATOR_CONTEXT Restore one operator and its native LS settings.
saved=load(fullfile(out,'operators',id,'specification.mat'),'operator'); op=saved.operator;
assert(op.id==id,'portfolio:StaleOperator','Operator identity mismatch.');
local=cfg; local.mu=op.mu; local.newton_delta=sqrt(op.mu);
local.m=op.A_size(1); local.n=op.A_size(2);
Aop=@(v,d) src.linalg.ls_op(v,d,@(z) op.A*z,@(z) (z'*op.A)');
G=@(v,d) src.linalg.ls_op(v,d,@(z) [op.A*z;sqrt(op.mu)*z], ...
    @(z) (z(1:local.m,:)'*op.A)'+sqrt(op.mu)*z(local.m+1:end,:));
end
