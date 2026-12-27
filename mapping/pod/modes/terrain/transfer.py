"""Transport-independent tile replay. Simulates the two stores on local disk."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import zlib,struct,sqlite3,json
home=Path(__file__).resolve().parent
T=64
def encode(n):
    data=np.load(home/f'depth{n}.npz')
    z=data['fitted']
    # signed cm (missing = -32768), provenance 0 absent / 1 acoustic / 2 inferred
    grid=np.zeros(z.shape,dtype=[('cm','<i2'),('source','u1')])
    grid['cm']=np.where(np.isfinite(z),np.rint(z*100),-32768)
    grid['source']=np.where(np.isfinite(data['direct']),1,np.isfinite(z)*2)
    tiles={}
    for y in range(0,len(z),T):
        for x in range(0,z.shape[1],T):
            a=grid[y:y+T,x:x+T]
            if not a['source'].any():continue
            payload=struct.pack('<HHHH',x,y,*a.shape)+a.tobytes()
            tiles[(x,y)]=zlib.compress(payload,6)
    return grid,tiles
def open_store(path):
    db=sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS tile (x integer,y integer, data blob, PRIMARY KEY(x,y))')
    return db
def replay(n):
    reference,tiles=encode(n)
    with TemporaryDirectory() as tmp:
        src=Path(tmp)/'pod.db'; dest=Path(tmp)/'mobile.db'
        a=open_store(src)
        with a:a.executemany('insert into tile values (?,?,?)',[(x,y,b) for (x,y),b in tiles.items()])
        a.close()
        manifest={k:zlib.crc32(v) for k,v in tiles.items()}
        def sync(limit,retry=False):
            a=open_store(src); b=open_store(dest)
            known={(x,y):zlib.crc32(d) for x,y,d in b.execute('select * from tile')}
            want=[k for k in tiles if known.get(k)!=manifest[k]][:limit]
            for x,y in want:
                packet=a.execute('select data from tile where x=? and y=?',(x,y)).fetchone()[0]
                assert zlib.crc32(packet)==manifest[x,y]
                with b:
                    for _ in range(1+int(retry)): b.execute('insert or replace into tile values (?,?,?)',(x,y,packet))
            a.close(); b.close()
            return len(want)
        part=sync(len(tiles)//3,True)
        # Disconnect, restart the app, replay a duplicate and repair one bad tile.
        b=open_store(dest)
        with b:b.execute("update tile set data=x'00' where rowid=(select min(rowid) from tile)")
        b.close()
        resumed=sync(len(tiles))
        assert resumed==len(tiles)-part+1 and sync(len(tiles))==0
        b=open_store(dest)
        grid=np.zeros_like(reference);grid['cm']=-32768
        for x,y,buf in b.execute('select * from tile'):
            data=zlib.decompress(buf)
            xx,yy,h,w=struct.unpack('<HHHH',data[:8])
            assert (xx,yy)==(x,y)
            grid[y:y+h,x:x+w]=np.frombuffer(data[8:],dtype=grid.dtype).reshape(h,w)
        b.close()
        assert np.array_equal(grid,reference)
        return dict(rows=n,tiles=len(tiles),compressed_bytes=sum(map(len,tiles.values())),before_disconnect=part,resumed_including_one_repair=resumed,mismatches=0)
if __name__=='__main__':
    r=[replay(int(f.stem[-1])) for f in sorted(home.glob('depth?.npz'))]
    print(r)
    (home/'transfer.json').write_text(json.dumps(r,indent=2))
