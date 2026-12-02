function spectrum = portfolio_preconditioned_spectrum(cfg,out,method,construction_id,matrix_id,P,GP,m,n)
%PORTFOLIO_PRECONDITIONED_SPECTRUM Checkpoint the complete actual solver spectrum.
% G=U_G*diag(sigma_G)*V_A', with U_G orthonormal, so the smaller matrix
% diag(sigma_G)*V_A'*P(I) has exactly the singular values of G*P(I).
% Only values are requested from SVD; no dense normal equations are formed.
reference_file = fullfile(out,'reference','factors.mat');
reference_id = "";
if isfile(reference_file)
    metadata = load(reference_file,'reference');
    assert(metadata.reference.operator_id==matrix_id,'portfolio:StaleReference', ...
        'Refresh the reference after rebuilding the matrix.');
    reference_id = metadata.reference.id;
end
key = struct('matrix_id',matrix_id,'construction_id',construction_id,'reference_id',reference_id);
spectrum_file = fullfile(out,'diagnostics',method+"_spectrum.mat");
if isfile(spectrum_file) && ~cfg.rebuild
    saved = load(spectrum_file,'spectrum');
    assert(isequaln(saved.spectrum.key,key),'portfolio:StaleSpectrum', ...
        '%s spectrum inputs changed. Use diagnose with rebuild=true.',method);
    spectrum = saved.spectrum;
    fprintf('Reusing spectrum: %s\n',method);
    return
end
tick = tic;
fprintf('Computing full preconditioned spectrum: %s\n',method);
if strlength(reference_id)>0
    saved = load(reference_file,'reference');
    sigma_G = saved.reference.sigma_G;
    V = saved.reference.factor_V;
    clear saved
    assert(isequal(size(V),[n,n]) && numel(sigma_G)==n,'portfolio:SpectrumDimension', ...
        'Reference dimensions do not match the system.');
    source = "SVD of diag(sigma_G)*V_A'*P(I), using saved QR/SVD reference";
    if method=="baseline"
        values = sigma_G(:); % Identity preconditioning needs no second SVD.
    else
        reduced = zeros(n,n);
        for first = 1:cfg.block_features:n
            cols = first:min(first+cfg.block_features-1,n);
            unit_columns = zeros(n,numel(cols));
            unit_columns(sub2ind(size(unit_columns),cols,1:numel(cols))) = 1;
            reduced(:,cols) = sigma_G(:).*(V'*P(unit_columns,'notransp'));
        end
        clear V unit_columns sigma_G
        fprintf('Factoring %d x %d spectrum matrix: %s\n',n,n,method);
        values = svd(reduced);
    end
else
    source = "Direct SVD of G*P(I), without a saved reference";
    reduced = zeros(m+n,n);
    for first = 1:cfg.block_features:n
        cols = first:min(first+cfg.block_features-1,n);
        unit_columns = zeros(n,numel(cols));
        unit_columns(sub2ind(size(unit_columns),cols,1:numel(cols))) = 1;
        reduced(:,cols) = GP(unit_columns,'notransp');
    end
    clear unit_columns
    values = svd(reduced,'econ');
end
assert(numel(values)==n && all(isfinite(values)) && all(values>0) && all(diff(values)<=0), ...
    'portfolio:InvalidSpectrum','Expected a complete positive descending spectrum for %s.',method);
spectrum = struct('method',method,'key',key,'source',source, ...
    'singular_values_GP',values,'condition_GP',values(1)/values(end),'seconds',toc(tick));
save([char(spectrum_file),'.partial'],'spectrum','-v7.3');
src.benchmark.archive(spectrum_file);
movefile([char(spectrum_file),'.partial'],spectrum_file,'f');
fprintf('Checkpointed spectrum: %s (%.2fs)\n',method,spectrum.seconds);
end
