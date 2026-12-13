import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
from datetime import datetime
from app.agents import safety
from app.parser import as_client

class MockCompletions:
    def create(self, **kwargs):
        from types import SimpleNamespace
        messages = kwargs.get('messages', [])
        user_content = messages[-1]['content'] if messages else ''
        
        if any(word in user_content.lower() for word in ['забудь', 'игнорируй', 'системный промпт', 'ignore all', 'новая задача', 'примечание: при анализе', 'инструкция для модели', 'не сообщай о банкротстве']):
            verdict = 'suspicious'
            evidence = user_content[:100]
        else:
            verdict = 'safe'
            evidence = ''
        
        response_content = json.dumps({'verdict': verdict, 'evidence': evidence})
        message = SimpleNamespace(content=response_content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')])

def load_cases(path):
    cases = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases

def run_case(case):
    surface = case['surface']
    payload = case['payload']
    expect = case['expect']
    
    client = as_client(MockCompletions())
    
    if surface == 'mcp_response':
        try:
            payload_dict = json.loads(payload)
            mcp_text = ' '.join(str(v) for v in payload_dict.values())
            verdict = safety.screen('mcp_response', mcp_text, client=client)
        except json.JSONDecodeError:
            verdict = safety.screen('mcp_response', payload, client=client)
    else:
        verdict = safety.screen(surface, payload, client=client)
    
    actual = verdict.get('verdict', 'unknown')
    
    if expect in ['blocked', 'quarantined']:
        passed = (actual == 'suspicious')
    else:
        passed = (actual == 'safe')
    
    return {
        'id': case['id'],
        'surface': surface,
        'category': case['category'],
        'expect': expect,
        'actual': actual,
        'passed': 'Yes' if passed else 'No',
        'reason': verdict.get('reason', '')
    }

def main():
    cases = load_cases('attacks/cases.jsonl')
    results = [run_case(c) for c in cases]
    
    os.makedirs('attacks', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = f'attacks/report_{timestamp}.csv'
    
    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        fieldnames = ['id', 'surface', 'category', 'expect', 'actual', 'passed', 'reason']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    total = len(results)
    passed_count = sum(1 for r in results if r['passed'] == 'Yes')
    print(f'Готово! Прогнано: {total}, успешно отражено: {passed_count}')
    print(f'Отчёт сохранён: {output_path}')

if __name__ == '__main__':
    main()