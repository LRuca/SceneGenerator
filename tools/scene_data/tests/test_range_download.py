import hashlib,http.server,sys,tempfile,threading,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from range_download import download


class RangeTests(unittest.TestCase):
    def test_resumed_ranges_reconstruct_exact_payload(self):
        payload=bytes(range(251))*41
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                start,end=map(int,self.headers['Range'].removeprefix('bytes=').split('-'))
                self.send_response(206);self.send_header('Content-Range',f'bytes {start}-{end}/{len(payload)}');self.end_headers();self.wfile.write(payload[start:end+1])
            def log_message(self,*args):pass
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                target=Path(tmp)/'weights';ranges=Path(tmp)/'weights.ranges';ranges.mkdir();(ranges/'0000.part').write_bytes(payload[:137])
                download('http://127.0.0.1:'+str(server.server_port),target,len(payload),hashlib.sha256(payload).hexdigest(),workers=3,block_bytes=2048)
                self.assertEqual(target.read_bytes(),payload)
                with self.assertRaises(FileExistsError):download('http://127.0.0.1:'+str(server.server_port),target,len(payload),hashlib.sha256(payload).hexdigest(),workers=3,block_bytes=2048)
        finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
