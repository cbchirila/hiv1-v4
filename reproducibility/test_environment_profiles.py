"""Read-only-project environment tests; all mutable data live in temporary fixtures."""
from pathlib import Path
import contextlib,csv,gzip,hashlib,importlib.util,io,json,os,runpy,shutil,subprocess,sys,tempfile,unittest
from unittest.mock import patch
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent
G=O.parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='v16_environment_test_')
        base=Path(cls.temp.name).resolve();assert base.is_relative_to(Path(tempfile.gettempdir()).resolve())
        cls.root=base/'project with spaces';cls.root.mkdir()
        approved=json.loads((G/'reproducibility/source_integrity_v16.json').read_text(encoding='utf-8'))
        for name in approved['files']:
            q=cls.root/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(G/name,q)
        shutil.copyfile(G/'reproducibility/source_integrity_v16.json',cls.root/'reproducibility/source_integrity_v16.json')
        cls.env=load('fixture_environments',cls.root/'reproducibility/environment_v16.py')
        cls.driver=load('fixture_driver',cls.root/'reproducibility/run_v16.py')
        cls.checker=load('fixture_checker',cls.root/'reproducibility/verify_source_integrity.py')
        assert cls.checker.verify_sources(cls.root)==48

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def observation(self,version='2026.09.1',gpu=False):
        return {'python':'3.11.18','rdkit':version,'rdkit_distribution':version,'pycuda_importable':gpu}

    def grouped_reference(self,step='6.2g',version='2026.09.1'):
        folder=self.root/('results - step'+step)/'00 - reference and cache';folder.mkdir(parents=True,exist_ok=True)
        pairs=[('rdkit',version),('complete','no'),('stage','standardization')]
        payload=io.StringIO(newline='');w=csv.writer(payload);w.writerow(['key','value']);w.writerows(pairs)
        raw=io.StringIO(newline='');w=csv.writer(raw);w.writerow(['_block_id','_batch_id','_logical_name','_revision','key','value'])
        w.writerows([('1','1','100_reference_metadata.csv.gz','1',k,v) for k,v in pairs])
        data=gzip.compress(raw.getvalue().encode(),mtime=0);(folder/'003_reference_metadata.csv.gz').write_bytes(data+b'uncommitted-tail')
        fields=['logical_name','kind','filename','offset','nbytes','nrows','fields_json','batch_id','revision','block_id','sha256']
        rec={'logical_name':'100_reference_metadata.csv.gz','kind':'reference_metadata','filename':'003_reference_metadata.csv.gz','offset':'0','nbytes':str(len(data)),'nrows':'3','fields_json':'["key", "value"]','batch_id':'1','revision':'1','block_id':'1','sha256':hashlib.sha256(payload.getvalue().encode()).hexdigest()}
        with gzip.open(folder/'002_csv_blocks.csv.gz','wt',encoding='utf-8',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerow(rec)
        with gzip.open(folder/'001_file_index.csv.gz','wt',encoding='utf-8',newline='') as h:w=csv.writer(h);w.writerow(['logical_name','filename']);w.writerows([('@index','001_file_index.csv.gz'),('csv_blocks.csv.gz','002_csv_blocks.csv.gz')])
        return folder

    def test_version_padding_is_equivalent(self):self.assertEqual(self.env.version_tuple('2026.09.1'),self.env.version_tuple('2026.9.1'))
    def test_patch_releases_are_distinct(self):self.assertNotEqual(self.env.version_tuple('2026.9.1'),self.env.version_tuple('2026.9.2'))
    def test_analysis_profile_rejects_patent_version(self):
        with self.assertRaisesRegex(ValueError,'2026.9.2 required'):self.env.validate_probe(self.observation(),self.env.profile(self.root,'analysis'))
    def test_gpu_requires_pycuda_without_cpu_fallback(self):
        with self.assertRaisesRegex(ValueError,'no CPU fallback'):self.env.validate_probe(self.observation(),self.env.profile(self.root,'patent-v16'),'gpu')
    def test_cpu_patent_does_not_require_pycuda(self):self.env.validate_probe(self.observation(),self.env.profile(self.root,'patent-v16'),'cpu')
    def test_python_series_is_checked(self):
        d=self.observation();d['python']='3.12.1'
        with self.assertRaisesRegex(ValueError,'Python 3.11 required'):self.env.validate_probe(d,self.env.profile(self.root,'patent-v16'))
    def test_native_and_distribution_versions_must_agree(self):
        d=self.observation();d['rdkit_distribution']='2026.9.2'
        with self.assertRaisesRegex(ValueError,'distribution'):self.env.validate_probe(d,self.env.profile(self.root,'patent-v16'))
    def test_cpu_gpu_use_same_patent_interpreter(self):
        for backend,step in [('cpu','6.2'),('gpu','6.2g')]:
            plan=dict(self.driver.plan(self.root,backend,python='analysis-python',patent_python='patent-python'))
            self.assertEqual(plan[step][0],'patent-python');self.assertEqual(plan['3'][0],'analysis-python');self.assertEqual(plan['7'][0],'analysis-python');self.assertIn('--curated',plan['5.4'])
    def test_step7_only_needs_analysis_environment(self):
        plan=self.driver.plan(self.root,'gpu','7','7',python='analysis-python',patent_python='missing-patent-python')
        with patch.object(self.env,'probe_python',return_value=self.observation('2026.09.2')) as probe:
            self.env.check_plan(self.root,plan)
        self.assertEqual(probe.call_args.args[1:4],('analysis-python','analysis','cpu'))
    def test_existing_environment_is_never_installed_or_upgraded(self):
        folder=self.root/'existing_env';python=self.env.environment_python(folder);python.parent.mkdir(parents=True,exist_ok=True);python.write_bytes(b'original-interpreter');stamp=python.stat().st_mtime_ns
        with patch.object(self.env,'probe_python',return_value=self.observation('2026.09.2')),patch.object(self.env.subprocess,'run',side_effect=AssertionError('No installer may run')):
            result=self.env.setup_environment(self.root,'analysis',folder)
        self.assertIn('no packages changed',result['action']);self.assertEqual(python.read_bytes(),b'original-interpreter');self.assertEqual(python.stat().st_mtime_ns,stamp)
    def test_mismatched_existing_environment_is_preserved(self):
        folder=self.root/'wrong_env';python=self.env.environment_python(folder);python.parent.mkdir(parents=True,exist_ok=True);python.write_bytes(b'original')
        with patch.object(self.env,'probe_python',side_effect=ValueError('RDKit mismatch')),patch.object(self.env.subprocess,'run',side_effect=AssertionError('No installer')):
            with self.assertRaisesRegex(ValueError,'mismatch'):self.env.setup_environment(self.root,'analysis',folder)
        self.assertEqual(python.read_bytes(),b'original')
    def test_setup_plan_creates_no_environment(self):
        folder=self.root/'planned_new_env';report=self.env.setup_environment(self.root,'patent-v16',folder,plan_only=True)
        self.assertFalse(folder.exists());self.assertIn('patent-v16',report['commands_for_new_environment_only'][1][-1])
    def test_check_only_creates_no_environment(self):
        folder=self.root/'absent_env'
        with self.assertRaisesRegex(ValueError,'No directory was created'):self.env.setup_environment(self.root,'analysis',folder,check_only=True)
        self.assertFalse(folder.exists())
    def test_metadata_reader_does_not_recover_or_truncate_tail(self):
        folder=self.grouped_reference();before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in folder.iterdir()}
        self.assertEqual(self.env.read_reference_metadata(folder)['rdkit'],'2026.09.1')
        self.assertEqual(before,{p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before})
    def test_mismatched_checkpoint_is_preserved(self):
        folder=self.grouped_reference('6.2','2026.09.1');before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in folder.iterdir()}
        with self.assertRaisesRegex(ValueError,'checkpoint requires RDKit'):self.env.check_saved_version(self.root,'6.2','2026.09.2')
        self.assertEqual(before,{p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before})
    def test_latest_appended_metadata_block_is_read(self):
        folder=self.grouped_reference('6.2g','2026.09.1')
        index=folder/'002_csv_blocks.csv.gz'
        with gzip.open(index,'rt',encoding='utf-8',newline='') as h:reader=csv.DictReader(h);fields=reader.fieldnames;rec=next(reader)
        first=(folder/rec['filename']).read_bytes()[:int(rec['nbytes'])]
        pairs=[('rdkit','2026.09.1'),('complete','yes')]
        payload=io.StringIO(newline='');w=csv.writer(payload);w.writerow(['key','value']);w.writerows(pairs)
        block=io.StringIO(newline='');w=csv.writer(block);w.writerows([('2','2','100_reference_metadata.csv.gz','2',k,v) for k,v in pairs])
        compressed=gzip.compress(block.getvalue().encode(),mtime=0)
        (folder/rec['filename']).write_bytes(first+compressed+b'unchanged-tail')
        rec.update(offset=str(len(first)),nbytes=str(len(compressed)),nrows='2',batch_id='2',revision='2',block_id='2',sha256=hashlib.sha256(payload.getvalue().encode()).hexdigest())
        with gzip.open(index,'wt',encoding='utf-8',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerow(rec)
        self.assertEqual(self.env.read_reference_metadata(folder)['complete'],'yes')
    def test_corrupted_metadata_checksum_is_rejected(self):
        folder=self.grouped_reference('6.2g','2026.09.1');index=folder/'002_csv_blocks.csv.gz'
        with gzip.open(index,'rt',encoding='utf-8',newline='') as h:reader=csv.DictReader(h);fields=reader.fieldnames;rec=next(reader)
        rec['sha256']='0'*64
        with gzip.open(index,'wt',encoding='utf-8',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerow(rec)
        before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in folder.iterdir()}
        with self.assertRaisesRegex(ValueError,'checksum mismatch'):self.env.read_reference_metadata(folder)
        self.assertEqual(before,{p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before})
    def test_matching_checkpoint_padding_is_accepted(self):
        self.grouped_reference('6.2','2026.09.2');self.env.check_saved_version(self.root,'6.2','2026.9.2')
    def test_unknown_reference_does_not_get_adopted(self):
        folder=self.root/'unknown_reference';folder.mkdir(exist_ok=True);(folder/'cache.csv.gz').write_bytes(b'unknown')
        with self.assertRaisesRegex(ValueError,'no filename index'):self.env.read_reference_metadata(folder)
    def test_step3_recorded_rdkit_is_checked(self):
        path=self.root/'results - step3/10 - execution/run_config.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{"versions":{"rdkit":"2026.9.2"}}')
        with self.assertRaisesRegex(ValueError,'Step 3 checkpoint requires'):self.env.check_saved_version(self.root,'3','2026.09.1')
    def test_environment_failure_precedes_extraction_and_scientific_execution(self):
        actual_runpy=runpy.run_path
        def fake(path):
            if Path(path).name=='environment_v16.py':return {'check_plan':lambda *a:(_ for _ in ()).throw(ValueError('fixture environment mismatch'))}
            return actual_runpy(path)
        with patch.object(self.driver,'ROOT',self.root),patch.object(runpy,'run_path',side_effect=fake),patch.object(self.driver,'prepare_snapshot',side_effect=AssertionError('No extraction')),patch.object(self.driver.subprocess,'call',side_effect=AssertionError('No analysis')):
            with self.assertRaisesRegex(ValueError,'fixture environment mismatch'):self.driver.main([])
    def test_environment_check_mode_runs_no_analysis(self):
        actual_runpy=runpy.run_path
        def fake(path):
            if Path(path).name=='environment_v16.py':return {'check_plan':lambda *a:[]}
            return actual_runpy(path)
        with patch.object(self.driver,'ROOT',self.root),patch.object(runpy,'run_path',side_effect=fake),patch.object(self.driver,'prepare_snapshot',side_effect=AssertionError('No extraction')),patch.object(self.driver.subprocess,'call',side_effect=AssertionError('No analysis')),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.driver.main(['--check-environments']),0)
    def test_derived_locks_only_change_rdkit(self):
        for platform in ['linux','windows']:
            analysis=(self.root/f'requirements-lock-{platform}.txt').read_text();patent=(self.root/f'reproducibility/environments/requirements-lock-{platform}-patent-v16.txt').read_text()
            self.assertEqual(analysis.replace('rdkit==2026.9.2','rdkit==2026.9.1'),patent)
    def test_windows_start_dry_run_uses_correct_interpreters(self):
        if os.name!='nt':self.skipTest('Windows batch check')
        env=dict(os.environ,V16_BOOTSTRAP_PYTHON=sys.executable)
        result=subprocess.run(['cmd','/d','/c',str(self.root/'start.bat'),'6.2g','--dry-run','--analysis-python','analysis-python','--patent-python','patent-python'],cwd=self.root,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr+result.stdout);self.assertIn('patent-python',result.stdout);self.assertIn('analysis-python',result.stdout);self.assertIn('results - step6.2g',result.stdout)
    def test_windows_setup_plan_does_not_install(self):
        if os.name!='nt':self.skipTest('Windows batch check')
        env=dict(os.environ,V16_BOOTSTRAP_PYTHON=sys.executable)
        result=subprocess.run(['cmd','/d','/c',str(self.root/'setup_env4.bat'),'--profile','patent-v16','--plan'],cwd=self.root,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr+result.stdout);self.assertIn('create new environment',result.stdout);self.assertFalse((self.root/'env4_patent_v16').exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
