import sys,tempfile,unittest
from pathlib import Path
import numpy as np
import imageio.v2 as io
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_conditioning_lineage import encode_and_compare,mapped_frames


class LineageTests(unittest.TestCase):
    def video(self,path):
        frames=[]
        for x in [5,10,20,30,40,40,40]:
            im=np.full((64,64,3),100,np.uint8);im[25:39,x:x+14]=[245,200,10];frames.append(im)
        io.mimwrite(path,frames,fps=16,codec='libx264',macro_block_size=1,quality=8)

    def test_declared_mapping_reproduces_and_reordered_middle_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.video(p/'parent.mp4');idx=[0,0,1,2,3,4,5,6,6]
            frames=mapped_frames(p/'parent.mp4',idx,[64,64])
            io.mimwrite(p/'good.mp4',frames,fps=24,codec='libx264',macro_block_size=1,quality=8)
            self.assertTrue(encode_and_compare(frames,p/'good.mp4',p/'good_audit',24)['passed'])
            wrong=frames.copy();wrong[2:6]=wrong[2:6][::-1]
            io.mimwrite(p/'bad.mp4',wrong,fps=24,codec='libx264',macro_block_size=1,quality=8)
            r=encode_and_compare(frames,p/'bad.mp4',p/'bad_audit',24)
            self.assertFalse(r['passed']);self.assertTrue(any(not row['identical'] for row in r['frames']))

    def test_frame_count_and_invalid_mapping_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.video(p/'parent.mp4')
            with self.assertRaises(ValueError):mapped_frames(p/'parent.mp4',[0,7],[64,64])
            frames=mapped_frames(p/'parent.mp4',[0,1,2],[64,64])
            self.assertFalse(encode_and_compare(frames,p/'parent.mp4',p/'count_audit',16)['passed'])


if __name__=='__main__':unittest.main()
