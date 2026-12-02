function properties=portfolio_matrix_properties(op,cfg,out)
%PORTFOLIO_MATRIX_PROPERTIES Checkpoint measured geometry of the actual LS A.
% Use a direct SVD of A: subtracting mu from sigma(G)^2 loses small values.
file=fullfile(out,'matrix','properties.mat');
key=struct('operator_id',op.id,'sketch_rank',cfg.l,'version',1);
if isfile(file)&&~cfg.rebuild
    saved=load(file,'properties'); properties=saved.properties;
    assert(isequaln(properties.key,key),'portfolio:StaleProperties', ...
        'Matrix-property inputs changed; regenerate with rebuild=true.');
    return
end
tick=tic; A=op.A; [m,n]=size(A); [U,S,V]=svd(A,'econ');
sigma=diag(S); sigma=sigma(1:min(m,n));
threshold=max(m,n)*eps(max(sigma)); r=sum(sigma>threshold);
% n eigenvalues of A'*A, including the structural nullspace when m<n.
sigma_normal=[sigma;zeros(n-numel(sigma),1)];
normal=sigma_normal.^2+op.mu;
row_norm=vecnorm(A,2,2); column_norm=vecnorm(A,2,1)';
left=sum(abs(U(:,1:r)).^2,2); normalized_left=NaN(m,1);
if r>0, normalized_left=(m/r)*left; end
leading_ranks=unique(min([10,cfg.l,2*cfg.l],r)); leading_ranks=leading_ranks(leading_ranks>0);
leading=zeros(n,numel(leading_ranks)); normalized_leading=leading;
for j=1:numel(leading_ranks)
    leading(:,j)=sum(abs(V(:,1:leading_ranks(j))).^2,2);
    normalized_leading(:,j)=(n/leading_ranks(j))*leading(:,j);
end
% Cosine similarity of the actual constraint-derived columns; no centering.
unit=A./column_norm'; correlation=unit'*unit;
correlation=max(-1,min(1,correlation));
correlation(column_norm==0,:)=NaN; correlation(:,column_norm==0)=NaN;
properties=struct('key',key,'operator_id',op.id,'mu',op.mu,'A_size',[m,n], ...
    'sigma_A',sigma,'sigma_A_normal',sigma_normal,'sigma_G',sqrt(normal), ...
    'normal_eigenvalues',normal,'ridge_filter',sigma_normal.^2./normal, ...
    'numerical_rank',r,'rank_threshold',threshold,'structural_nullity',max(0,n-m), ...
    'deflation_rank',(0:numel(sigma))','deflation_spectral',[sigma;0], ...
    'deflation_frobenius',[sqrt(flipud(cumsum(flipud(sigma.^2))));0], ...
    'row_norm',row_norm,'column_norm',column_norm,'left_leverage',left, ...
    'normalized_left_leverage',normalized_left,'leading_ranks',leading_ranks, ...
    'leading_right_leverage',leading,'normalized_leading_right_leverage',normalized_leading, ...
    'column_cosine_similarity',correlation,'seconds',toc(tick));
if cfg.rebuild, src.benchmark.archive(file); end
portfolio_save(file,struct('properties',properties));
end
