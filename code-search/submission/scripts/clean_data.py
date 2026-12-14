"""Create a separate, reproducible Java clean-data version; never overwrite inputs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
VERSION = 'java_clean_v1'
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')
HTML_TAG = re.compile(r'<\s*/?\s*(?:p|br|pre|code|a|img|ul|ol|li|b|i|em|strong|table|tr|td|th|tbody|thead|div|span|h[1-6]|blockquote|dl|dt|dd|hr|font|u|small|sup|sub|center)\b[^>]*>', re.I)
HTML_COMMENT = re.compile(r'<\s*!\s*-\s*-[\s\S]*?-\s*-\s*>')
INLINE_DOC = re.compile(r'\{\s*@\s*(?:link|linkplain|code|literal|value)\b\s*([^{}]*)\}', re.I)
DOC_TAG = re.compile(r'(?<!\w)@\s*(?:param|return|throws|exception|see|since|deprecated|author|version)\b', re.I)
ENTITY = re.compile(r'&\s*(#[xX]\s*[0-9a-fA-F]+|#\s*\d+|[A-Za-z][A-Za-z0-9]+)\s*;')
PLACEHOLDERS = {('non','javadoc'),('begin','user','doc','end','user','doc'),('inheritdoc',),('todo',),('fixme',)}


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def pair_hash(query, code):
    return hashlib.blake2b(json.dumps([query,code],ensure_ascii=False).encode('utf-8'),digest_size=16).digest()


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def word_key(text):
    return tuple(re.findall(r'[^\W\d_]+',text.casefold(),flags=re.UNICODE))


def clean_query(query):
    if '\ufffd' in query:return None,'query_replacement_character'
    if word_key(query) in PLACEHOLDERS:return None,'placeholder_query'
    result=unicodedata.normalize('NFC',query)
    for _ in range(8):
        previous=result
        result=ENTITY.sub(lambda m:'&'+re.sub(r'\s+','',m[1])+';',result)
        result=html.unescape(result)
        result=HTML_COMMENT.sub(' ',result)
        result=HTML_TAG.sub(' ',result)
        result=INLINE_DOC.sub(lambda m:' '+m[1]+' ',result)
        result=DOC_TAG.sub(' ',result)
        result=re.sub(r'^\s*/\s*\*+\s*','',result)
        result=re.sub(r'\s*\*+\s*/\s*$','',result)
        result=CONTROL.sub(' ',result)
        result=' '.join(result.split())
        result=unicodedata.normalize('NFC',result)
        if result==previous:break
    else:return None,'unstable_markup'
    if '\ufffd' in result:return None,'query_replacement_character_after_decode'
    if word_key(result) in PLACEHOLDERS:return None,'placeholder_query'
    if not any(c.isalpha() for c in result):return None,'query_without_letters'
    if '<CODESPLIT>' in result:return None,'reserved_delimiter'
    return result,None


def snapshot(workspace):
    """Metadata of every existing workspace file outside this new directory."""
    result={}
    for directory,subdirs,files in os.walk(workspace):
        subdirs[:]=[d for d in subdirs if (Path(directory)/d).resolve()!=ROOT]
        for name in files:
            p=Path(directory)/name
            st=p.stat()
            result[str(p.relative_to(workspace))]=[st.st_size,st.st_mtime_ns]
    return result


def emit(stream, value):
    stream.write(json.dumps(value,ensure_ascii=False)+'\n')


def load_pairs(path, split, ledger):
    positives,seen=[],set()
    stats=Counter()
    with path.open(encoding='utf-8') as source:
        for line_number,line in enumerate(source,1):
            stats['input_rows']+=1
            fields=line.rstrip('\r\n').split('<CODESPLIT>')
            log={'split':split,'source_line':line_number}
            if len(fields)!=5 or fields[0] not in {'0','1'}:
                stats['invalid_record']+=1;emit(ledger,{**log,'action':'drop','reason':'invalid_record'});continue
            label=int(fields[0]);stats[f'input_label_{label}']+=1
            if label==0:
                stats['old_negatives_discarded']+=1
                emit(ledger,{**log,'action':'discard_old_negative','reason':'rebuild_negative_sampling'})
                continue
            query,reason=clean_query(fields[3])
            if not fields[4].strip():reason='empty_code'
            if CONTROL.search(fields[4]):reason='code_control_character'
            if reason:
                stats['dropped_positive_'+reason]+=1
                emit(ledger,{**log,'action':'drop_positive','reason':reason,'query':fields[3][:500]});continue
            key=pair_hash(query,fields[4])
            if key in seen:
                stats['duplicate_clean_positive']+=1
                emit(ledger,{**log,'action':'drop_positive','reason':'duplicate_clean_pair'});continue
            seen.add(key)
            positives.append({'source_line':line_number,'url':fields[1],'function':fields[2],
                              'query':query,'code':fields[4]})
            if query!=fields[3]:
                stats['positive_query_changed']+=1
                emit(ledger,{**log,'action':'normalize_query','before':fields[3],'after':query})
            if line_number%100000==0:print(split,'source line',line_number,flush=True)
    stats['retained_positives']=len(positives)
    return positives,stats


def write_pairs(positives,split,data_dir,reports,seed):
    code_rows=[];code_lookup={};known=defaultdict(set);query_counts=Counter()
    for row in positives:
        code=row['code']
        if code not in code_lookup:
            code_lookup[code]=len(code_rows);code_rows.append(row)
        known[row['query']].add(code_lookup[code]);query_counts[row['query']]+=1
    if not positives:raise ValueError(f'No positive examples in {split}')
    for query,n in query_counts.items():
        if len(code_rows)-len(known[query])<n:
            raise ValueError(f'Not enough distinct unknown codes to balance query: {query[:100]}')
    rng=random.Random(seed);used=defaultdict(set);pairs=[]
    for index,row in enumerate(positives):
        own=code_lookup[row['code']]
        pairs.append((index,own,1))
        excluded=known[row['query']];selected=used[row['query']]
        while True:
            candidate=rng.randrange(len(code_rows))
            if candidate not in excluded and candidate not in selected:break
        selected.add(candidate);pairs.append((index,candidate,0))
    rng.shuffle(pairs)
    with (data_dir/f'{split}.txt').open('w',encoding='utf-8',newline='\n') as output, (reports/f'{split}_provenance.jsonl').open('w',encoding='utf-8',newline='\n') as provenance:
        for line_number,(index,code_index,label) in enumerate(pairs,1):
            row,code_row=positives[index],code_rows[code_index]
            output.write('<CODESPLIT>'.join([str(label),row['url'],row['function'],row['query'],code_row['code']])+'\n')
            emit(provenance,{'output_line':line_number,'label':label,'query_source_line':row['source_line'],
                             'code_source_line':code_row['source_line'],'generated_negative':label==0})
    return {'output_rows':len(pairs),'positive_rows':len(positives),'negative_rows':len(positives),
            'unique_candidate_codes':len(code_rows),'negative_sampling_seed':seed},set(map(text_hash,code_lookup))


def clean_test(path,output_path,reports,ledger):
    stats=Counter();seen=set();codes=set()
    with path.open(encoding='utf-8') as source, output_path.open('w',encoding='utf-8',newline='\n') as output, (reports/'test_provenance.jsonl').open('w',encoding='utf-8',newline='\n') as provenance:
        for line_number,line in enumerate(source,1):
            stats['input_rows']+=1
            try:
                row=json.loads(line)
                if row.get('language')!='java':raise ValueError('not_java')
                for key in ['code_tokens','docstring_tokens']:
                    if not isinstance(row.get(key),list) or not all(isinstance(x,str) for x in row[key]):raise ValueError('invalid_tokens')
                if not isinstance(row.get('code'),str):raise ValueError('invalid_raw_code')
            except (ValueError,TypeError) as exc:
                stats['invalid_record']+=1;emit(ledger,{'split':'test','source_line':line_number,'action':'drop','reason':str(exc)});continue
            original=' '.join(row['docstring_tokens']);code=' '.join(row['code_tokens'])
            query,reason=clean_query(original)
            if not code.strip() or not row['code'].strip():reason='empty_code'
            if CONTROL.search(code):reason='code_control_character'
            key=pair_hash(query or '',code)
            if reason is None and key in seen:reason='duplicate_clean_pair'
            if reason:
                stats['dropped_'+reason]+=1;emit(ledger,{'split':'test','source_line':line_number,'action':'drop','reason':reason,'query':original[:500]});continue
            seen.add(key);codes.add(text_hash(code))
            row['docstring']=query;row['docstring_tokens']=query.split()
            row['cleaning_provenance']={'version':VERSION,'source_line':line_number,'original_query_sha256':text_hash(original)}
            emit(output,row);stats['output_rows']+=1
            emit(provenance,{'output_line':stats['output_rows'],'source_line':line_number})
            if query!=original:
                stats['query_changed']+=1;emit(ledger,{'split':'test','source_line':line_number,'action':'normalize_query','before':original,'after':query})
    return dict(stats),codes


def verify_data(data_dir):
    result={}
    for split in ['train','valid']:
        pairs=set();queries=defaultdict(Counter);labels=Counter();positive_codes=set();negative_codes=set()
        with (data_dir/f'{split}.txt').open(encoding='utf-8') as stream:
            for line in stream:
                a=line.rstrip('\r\n').split('<CODESPLIT>')
                assert len(a)==5 and a[0] in {'0','1'}
                label=int(a[0]);query,code=a[3:]
                assert clean_query(query)==(query,None) and code.strip() and not CONTROL.search(code)
                key=pair_hash(query,code)
                assert key not in pairs,'Duplicate or conflicting output pair'
                pairs.add(key);labels[label]+=1;queries[query][label]+=1
                (positive_codes if label else negative_codes).add(text_hash(code))
        assert labels[0]==labels[1]>0
        assert all(c[0]==c[1] for c in queries.values())
        assert negative_codes<=positive_codes
        result[split]={'rows':sum(labels.values()),'positive_rows':labels[1],'negative_rows':labels[0],
                       'duplicate_or_conflicting_pairs':0,'all_negative_codes_from_same_split':True}
    seen=set();n=0
    with (data_dir/'test.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);query=' '.join(row['docstring_tokens']);code=' '.join(row['code_tokens'])
            assert row['docstring']==query and clean_query(query)==(query,None)
            key=pair_hash(query,code);assert key not in seen;seen.add(key);n+=1
    result['test']={'rows':n,'duplicate_pairs':0}
    return result


def run(paths,output,seed=42,protect_workspace=True):
    output=output.resolve()
    if not output.is_relative_to(ROOT):raise ValueError('All outputs must stay inside data_cleaning/')
    data_dir=output/'data/java';reports=output/'reports'
    if data_dir.exists() or reports.exists():raise FileExistsError('Output already exists; choose a fresh directory inside data_cleaning/')
    before=snapshot(ROOT.parent.parent) if protect_workspace else None
    source_hashes={k:file_hash(v) for k,v in paths.items()}
    reports.mkdir(parents=True);data_dir.mkdir(parents=True)
    stats={};code_sets={}
    with (reports/'changes.jsonl').open('w',encoding='utf-8',newline='\n') as ledger:
        for i,split in enumerate(['train','valid']):
            positive,counts=load_pairs(paths[split],split,ledger)
            generated,codes=write_pairs(positive,split,data_dir,reports,seed+i)
            stats[split]={**dict(counts),**generated};code_sets[split]=codes
            print(split,json.dumps(stats[split]),flush=True)
            del positive
        stats['test'],code_sets['test']=clean_test(paths['test'],data_dir/'test.jsonl',reports,ledger)
    verification=verify_data(data_dir)
    cross={}
    for a,b in [('train','valid'),('train','test'),('valid','test')]:
        cross[a+'__'+b]={'exact_shared_codes':len(code_sets[a]&code_sets[b])}
    for split,path in paths.items():
        if file_hash(path)!=source_hashes[split]:raise RuntimeError('Original source changed')
    if protect_workspace and snapshot(ROOT.parent.parent)!=before:
        raise RuntimeError('Workspace files outside data_cleaning changed; investigate before accepting results')
    report={'version':VERSION,'seed':seed,'sources':{k:{'path':str(v.resolve()),'sha256':source_hashes[k]} for k,v in paths.items()},
            'splits':stats,'cross_split':cross,'verification':verification,
            'original_sources_unchanged':True,'other_workspace_files_unchanged':True if protect_workspace else 'not_checked',
            'policy':{'query_cleanup':'Unicode-aware placeholder rejection; HTML/Javadoc formatting removal preserving body; reject unrecoverable replacement characters; NFC and whitespace normalization',
                      'negatives':'Discard all original negatives; generate one distinct negative per retained positive within the same split, excluding every known positive code for the cleaned query',
                      'code':'Unchanged; no comment removal or AST rewriting; reject empty/control-character model code',
                      'duplicates':'Deduplicate exact cleaned positive query/code pairs; preserve meaningful short/non-English descriptions and approximate code clones',
                      'unresolved_review':'Comment-overlap and heuristic clone candidates are not automatically removed. No compilation/AST validation. No model training or test-candidate rebuilding.'},
            'files':{str(p.relative_to(output)):{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in data_dir.iterdir()}}
    (reports/'cleaning_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (reports/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print('Completed:',output,flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=Path('E:/FilePackage/information retrieval/codesearch_data')
    parser.add_argument('--train',type=Path,default=base/'train_valid/java/train.txt')
    parser.add_argument('--valid',type=Path,default=base/'train_valid/java/valid.txt')
    parser.add_argument('--test',type=Path,default=base/'java_test_0.jsonl/java_test_0.jsonl')
    parser.add_argument('--output-dir',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    run({'train':args.train,'valid':args.valid,'test':args.test},args.output_dir,args.seed)


if __name__=='__main__':main()
