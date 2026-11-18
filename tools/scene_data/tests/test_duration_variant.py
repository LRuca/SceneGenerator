import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import test_seedance_client as fixtures
from make_duration_variant import create_variant


class DurationTests(unittest.TestCase):
    def test_only_requested_duration_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=root/'parent';parent.mkdir();fixtures.ProviderTests().fixture(parent)
            p=parent/'manifest.json';before=json.loads(p.read_text());before['duration_s']=4;p.write_text(json.dumps(before))
            (parent/'seedance_task.json').write_text('do not copy');(parent/'submitted_request.json').write_text('private')
            out=root/'duration4';after=create_variant(parent,out)
            self.assertEqual(after['provider_params'],{**before['provider_params'],'duration':4})
            for key in ['prompt','reference_video']:self.assertEqual(after[key]['sha256'],before[key]['sha256'])
            self.assertEqual(sorted(p.name for p in out.iterdir()),['acceptance.json','manifest.json','prompt.txt','references','white_model_reference.mp4'])
            self.assertEqual(json.loads(p.read_text()),before)


if __name__=='__main__':unittest.main()
