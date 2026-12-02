function model=portfolio_prepare_model(cfg,out)
%PORTFOLIO_PREPARE_MODEL Masked chronological training input and provenance.
[input,metadata,key]=portfolio_input(cfg); file=fullfile(out,'model.mat');
if isfile(file)&&~cfg.rebuild
    saved=load(file,'model'); model=saved.model;
    assert(isequaln(model.key,key),'portfolio:StaleModel','Model inputs changed; rebuild prepare in a new output case.');
    return
end
% Rank on training validity only, with a symbol tie break independent of storage order.
valid_counts=zeros(input.shape(2),1);
for first=1:cfg.block_rows:input.shape(1)
    rows=first:min(first+cfg.block_rows-1,input.shape(1));
    [X,~,~,valid]=read_prepared_rows(input,metadata,rows);
    assert(all(isfinite(X(valid))&X(valid)>-1),'portfolio:Returns', ...
        'Observed simple returns must be finite and greater than -1.');
    valid_counts=valid_counts+sum(valid,1)';
end
ranking=table(-valid_counts,metadata.symbols,(1:input.shape(2))', ...
    'VariableNames',{'negative_count','symbol','source_column'});
ranking=sortrows(ranking,{'negative_count','symbol'});
columns=ranking.source_column(1:cfg.n_assets);
returns=zeros(input.shape(1),cfg.n_assets); source_ids=zeros(input.shape(1),1);
selected_rows=zeros(input.shape(1),1); count=0; scanned=0;
limit=input.shape(1); if ~isempty(cfg.max_samples), limit=cfg.max_samples; end
for first=1:cfg.block_rows:input.shape(1)
    rows=first:min(first+cfg.block_rows-1,input.shape(1));
    [X,~,ids,valid]=read_prepared_rows(input,metadata,rows);
    good=find(all(valid(:,columns),2)&all(isfinite(X(:,columns)),2));
    take=min(numel(good),limit-count);
    if take>0
        chosen=good(1:take); dest=count+(1:take);
        returns(dest,:)=X(chosen,columns); source_ids(dest)=ids(chosen);
        selected_rows(dest)=rows(chosen); count=count+take;
    end
    scanned=rows(end);
    if count==limit, scanned=rows(good(take)); break; end
end
assert(isempty(cfg.max_samples)||count==cfg.max_samples,'portfolio:CompleteRows', ...
    'Only %d complete training rows; requested %d.',count,cfg.max_samples);
assert(count>cfg.n_factors,'portfolio:CompleteRows','Not enough complete rows for risk estimation.');
R=returns(1:count,:); model=portfolio_reduction(R,cfg);
[~,~,checked_key]=portfolio_input(cfg);
assert(isequaln(key,checked_key),'portfolio:ChangedInput','Training bytes changed during model preparation.');
model.key=key;
model.id=portfolio_hash(struct('key',key,'numerical_model',[model.means;model.asset_variance;model.F(:)]));
model.symbols=metadata.symbols(columns); model.source_column_indices=columns;
model.selected_valid_training_counts=valid_counts(columns);
model.training_valid_counts=valid_counts;
model.training_rows=input.shape(1); model.training_assets=input.shape(2);
model.source_ids=source_ids(1:count); model.prepared_row_indices=selected_rows(1:count);
assert(all(diff(model.source_ids)>0),'portfolio:Chronology','Source IDs must increase strictly.');
model.scanned_training_rows=scanned; model.dropped_incomplete_rows=scanned-count;
for name=["source_id_base","source_dates"]
    model.(name)=metadata.(name);
end
model.source=metadata.manifest.source; model.input_directory=string(input.directory);
model.source_id_gaps=sum(diff(model.source_ids)>1); model.valid_zero_returns=sum(R==0,'all');
model.retained_dates=metadata.source_dates(model.source_ids);
if cfg.rebuild, src.benchmark.archive(file); end
portfolio_save(file,struct('model',model));
provenance=rmfield(model,["Qdiag","q","C","lower","upper","F","sigma_returns"]);
fid=fopen(fullfile(out,'provenance.json'),'w'); assert(fid>=0,'portfolio:Output','Cannot write provenance.');
clean=onCleanup(@() fclose(fid)); fprintf(fid,'%s\n',jsonencode(provenance,PrettyPrint=true));
fprintf('Prepared OSQP portfolio: %d observations, %d assets, %d factors; G %d x %d.\n', ...
    count,cfg.n_assets,cfg.n_factors,model.dimensions.G);
end
