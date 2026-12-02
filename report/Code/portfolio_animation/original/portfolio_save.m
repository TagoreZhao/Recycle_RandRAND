function portfolio_save(file,values)
%PORTFOLIO_SAVE Atomic checkpoint in the destination filesystem.
folder=fileparts(file); if ~isfolder(folder), mkdir(folder); end
partial=[tempname(folder),'.partial'];
save(partial,'-struct','values','-v7.3','-nocompression');
movefile(partial,file,'f');
end
