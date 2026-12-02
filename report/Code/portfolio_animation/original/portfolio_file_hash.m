function hash = portfolio_file_hash(file)
%PORTFOLIO_FILE_HASH SHA-256 using bounded reads, never load an archive.
fid=fopen(file,'rb'); assert(fid>=0,'portfolio:MissingData','Cannot read %s.',file);
cleanup=onCleanup(@() fclose(fid));
digest=java.security.MessageDigest.getInstance('SHA-256');
while true
    bytes=fread(fid,1024*1024,'*uint8');
    if isempty(bytes), break; end
    digest.update(typecast(bytes,'int8'));
end
hash=string(lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2)',1,[])));
end
