function portfolio_replay_plots(root,t)
%PORTFOLIO_REPLAY_PLOTS Put all inspection figures beside each system's metrics.
% Operator figures are computed once. Only PNG/PDF/CSV and indexes are copied;
% numerical factorizations and plot-data MAT checkpoints remain shared.
registry=portfolio_methods(); sources=cell(numel(t.operator_ids),1); keys=strings(numel(sources),1);
presentation_hash=portfolio_file_hash(mfilename('fullpath')+".m");
for i=1:numel(t.operator_ids)
    operator_id=t.operator_ids(i); backend=fullfile('operators',operator_id);
    files=struct('source',{},'destination',{},'sha256',{},'bytes',{});
    for group=["matrix","approximation"]
        entries=dir(fullfile(root,backend,group,'*'));
        for j=1:numel(entries)
            [~,~,extension]=fileparts(entries(j).name);
            if entries(j).isdir||~ismember(string(extension),[".png",".pdf",".csv",".md"]), continue; end
            relative=fullfile(backend,group,entries(j).name);
            files(end+1)=entry(root,relative,fullfile(group,entries(j).name)); %#ok<AGROW>
        end
    end
    for extension=["png","pdf","csv"]
        relative=fullfile(backend,'diagnostics',"normal_spectra."+extension);
        if isfile(fullfile(root,relative))
            files(end+1)=entry(root,relative,fullfile('approximation',"normal_spectra."+extension)); %#ok<AGROW>
        end
        relative=fullfile('report',"portfolio_weights."+extension);
        if isfile(fullfile(root,relative))
            files(end+1)=entry(root,relative,fullfile('matrix',"portfolio_weights."+extension)); %#ok<AGROW>
        end
    end
    relative=fullfile(backend,'plot_formulas.csv');
    if isfile(fullfile(root,relative)), files(end+1)=entry(root,relative,"plot_formulas.csv"); end
    sources{i}=files;
    keys(i)=portfolio_hash(struct('layout_version',1,'presentation_hash',presentation_hash,'operator_id',operator_id,'sources',files));
end
replays=fullfile(root,'replays'); if ~isfolder(replays), mkdir(replays); end
fid=fopen(fullfile(replays,'README.md'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'# System replays and plots\n\n[Overall report](../report/README.md)\n\n');
fprintf(fid,'Each system folder contains matrix, approximation and solver-metric figures. Shared properties are computed once per operator and copied here for inspection.\n\n');
fprintf(fid,'| System | Operator | Rho | Matrix | Approximation | Solver metrics |\n|---|---:|---:|---|---|---|\n');
for system_id=1:t.iteration
    name=sprintf('system_%06d',system_id); folder=fullfile(replays,name);
    if ~isfolder(folder), continue; end % Selection never creates unused RHS replays.
    operator_id=t.history.operator_id(system_id); index=find(t.operator_ids==operator_id,1);
    files=sources{index}; key=keys(index); manifest_file=fullfile(folder,'plot_manifest.json');
    complete=false;
    if isfile(manifest_file)
        saved=jsondecode(fileread(manifest_file));
        complete=string(saved.key)==key&&saved.system_id==system_id&&string(saved.operator_id)==operator_id;
        for j=1:numel(files)
            target=fullfile(folder,files(j).destination); info=dir(target);
            complete=complete&&isfile(target);
            if ~endsWith(files(j).destination,'.md')&&~isempty(info), complete=complete&&info.bytes==files(j).bytes; end
        end
    end
    if ~complete
        for group=["matrix","approximation"], if ~isfolder(fullfile(folder,group)), mkdir(fullfile(folder,group)); end; end
        for j=1:numel(files), copyfile(fullfile(root,files(j).source),fullfile(folder,files(j).destination),'f'); end
        for group=["matrix","approximation"]
            path=fullfile(folder,group,'README.md');
            if ~isfile(path), continue; end
            text=fileread(path); shared="../../../operators/"+operator_id+"/";
            text=replace(string(text),"[Shared operator](../README.md)", ...
                "[This system replay](../README.md) | [Shared operator]("+shared+"README.md)");
            text=replace(text,"(../plot_data.mat)","("+shared+"plot_data.mat)");
            text=replace(text,"(properties.mat)","("+shared+"matrix/properties.mat)");
            if group=="matrix"&&isfile(fullfile(folder,group,'portfolio_weights.png'))
                text=text+sprintf('\n## Final captured portfolio weights\n\n[<img src="portfolio_weights.png" width="600">](portfolio_weights.png)\n\n[PNG](portfolio_weights.png) | [PDF](portfolio_weights.pdf) | [Weights](portfolio_weights.csv)\n\nThese are the final optimizer weights, shared across the replay views; they are not the multiplier solution of this inner system.\n');
            elseif group=="approximation"&&isfile(fullfile(folder,group,'normal_spectra.png'))
                text=text+sprintf('\n## Squared preconditioned spectra\n\n[<img src="normal_spectra.png" width="600">](normal_spectra.png)\n\n[PNG](normal_spectra.png) | [PDF](normal_spectra.pdf) | [CSV](normal_spectra.csv)\n\nValues are squared singular values of G P.\n');
            end
            write_text(path,text);
        end
        manifest=struct('layout_version',1,'system_id',system_id,'operator_id',operator_id,'key',key,'files',files);
        write_text(manifest_file,jsonencode(manifest,PrettyPrint=true));
    end
    system_index(folder,system_id,operator_id,t.history.rho(system_id),registry);
    fprintf(fid,'| [%d](%s/README.md) | %d | %.6g | [Matrix](%s/matrix/README.md) | [Approximation](%s/approximation/README.md) | [Metrics](%s/metrics/README.md) |\n', ...
        system_id,name,index,t.history.rho(system_id),name,name,name);
end
end
function item=entry(root,source,destination)
file=fullfile(root,source); info=dir(file);
item=struct('source',string(source),'destination',string(destination),'sha256',portfolio_file_hash(file),'bytes',info.bytes);
end
function write_text(file,text)
temporary=tempname(fileparts(file));
fid=fopen(temporary,'w'); clean=onCleanup(@() fclose(fid)); fprintf(fid,'%s\n',text); clear clean
movefile(temporary,file,'f');
end
function system_index(folder,id,operator_id,rho,registry)
text=string(sprintf('# Captured ADMM system %d\n\n[Matrix properties](matrix/README.md) | [Approximation properties](approximation/README.md) | [Solver metrics](metrics/README.md)\n\n',id));
for item=["summary.csv","reference.mat"]
    if isfile(fullfile(folder,item)), text=text+sprintf('[%s](%s) | ',item,item); end
end
text=text+sprintf('[Shared numerical operator](../../operators/%s/README.md) | [Captured system](../../systems/system_%06d.mat)\n\nOperator `%s`; rho %.17g. Matrix/approximation figures match this operator. LS unknowns are scaled multipliers; replay results never advance ADMM.\n',operator_id,id,operator_id,rho);
write_text(fullfile(folder,'README.md'),text);
metrics=fullfile(folder,'metrics'); if ~isfolder(metrics), mkdir(metrics); end
text="# Solver metrics\n\n[This system](../README.md) | [Matrix properties](../matrix/README.md) | [Approximation properties](../approximation/README.md)\n\n";
text=replace(text,"\n",newline); % Literal MATLAB string escapes are not newlines.
text=text+"Full saved numerical histories:"+newline+newline;
for j=1:numel(registry.ids)
    file=registry.ids(j)+"_history.csv";
    if isfile(fullfile(metrics,file)), text=text+sprintf('- [%s](%s)\n',registry.labels(j),file); end
end
entries=dir(fullfile(metrics,'*.png'));
for j=1:numel(entries)
    [~,name]=fileparts(entries(j).name);
    text=text+sprintf('\n## %s\n\n[<img src="%s.png" width="600">](%s.png)\n\n[PNG](%s.png)',replace(name,'_',' '),name,name,name);
    if isfile(fullfile(metrics,name+".pdf")), text=text+sprintf(' | [PDF](%s.pdf)',name); end
    text=text+newline;
end
if isempty(entries), text=text+newline+"Convergence PNG/PDF figures have not been requested for this replay; full metric histories are available above."+newline; end
write_text(fullfile(metrics,'README.md'),text);
end
