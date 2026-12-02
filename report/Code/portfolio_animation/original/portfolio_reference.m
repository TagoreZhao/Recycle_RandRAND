function reference=portfolio_reference(op,out)
%PORTFOLIO_REFERENCE Independent augmented QR and complete SVD, also for wide A.
folder=fullfile(out,'operators',op.id,'reference'); file=fullfile(folder,'factors.mat');
if isfile(file)
    saved=load(file,'reference'); reference=saved.reference;
    assert(reference.operator_id==op.id,'portfolio:StaleReference','Reference operator changed.'); return
end
tick=tic; G=[op.A;sqrt(op.mu)*eye(op.A_size(2))];
[Q,R]=qr(G,0); [U,S,V]=svd(G,'econ'); sigma=diag(S);
reference=struct('operator_id',op.id,'id',portfolio_hash(struct('operator',op.id,'algorithm',"augmented_qr_svd_v1")), ...
    'Q',Q,'R',R,'factor_U',U,'factor_V',V,'sigma_G',sigma,'normG2',sigma(1),'normGFro',norm(sigma), ...
    'condition',sigma(1)/sigma(end),'seconds',toc(tick));
portfolio_save(file,struct('reference',reference));
end
