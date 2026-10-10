"""AST-located, single-edit C++ mutations with explicit source provenance.

A mutation is only a proposal. Compilation and a verified failure witness are
required downstream before it is labeled an incorrect program.
"""
import hashlib
from tree_sitter import Language, Parser
import tree_sitter_cpp

REPLACEMENTS={b'<':[b'<=',b'>'],b'<=':[b'<',b'>='],b'>':[b'>=',b'<'],b'>=':[b'>',b'<='],
 b'==':[b'!='],b'!=':[b'=='],b'+':[b'-'],b'-':[b'+'],b'*':[b'+'],b'&&':[b'||'],b'||':[b'&&']}


def sha(source: bytes):return hashlib.sha256(source).hexdigest()


def propose(source: str):
    data=source.encode();parser=Parser(Language(tree_sitter_cpp.language()))
    tree=parser.parse(data)
    if tree.root_node.has_error:return []
    stack=[tree.root_node];proposals=[];seen=set()
    while stack:
        node=stack.pop();stack.extend(reversed(node.children))
        edits=[]
        if node.type=='binary_expression':
            op=node.child_by_field_name('operator')
            if op:
                old=data[op.start_byte:op.end_byte]
                edits=[(op.start_byte,op.end_byte,old,new,'binary_operator') for new in REPLACEMENTS.get(old,[])]
        elif node.type=='number_literal' and data[node.start_byte:node.end_byte] in [b'0',b'1',b'2']:
            old=data[node.start_byte:node.end_byte]
            edits=[(node.start_byte,node.end_byte,old,str(int(old)+1).encode(),'small_constant')]
        for start,end,old,new,kind in edits:
            mutated=data[:start]+new+data[end:];h=sha(mutated)
            if h in seen:continue
            seen.add(h)
            proposals.append({'source_kind':'synthetic_mutation','parent_sha256':sha(data),'source_sha256':h,
              'operator':kind,'start_byte':start,'end_byte':end,'before':old.decode(),'after':new.decode(),
              'source':mutated.decode(),'status':'unverified_proposal'})
    return proposals
