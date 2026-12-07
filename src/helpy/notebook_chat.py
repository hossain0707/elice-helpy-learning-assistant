"""Supplementary Qwen3 notebook interface; no new agent, model or retrieval."""
import html
import json
import re


def helpy_badge(working=False):
    state = 'helpy-badge helpy-thinking' if working else 'helpy-badge'
    star = 'M0 -9L0 9M-7.8 -4.5L7.8 4.5M-7.8 4.5L7.8 -4.5'
    return (f'<svg class="{state}" viewBox="0 0 130 76" xmlns="http://www.w3.org/2000/svg" '
            'role="img" aria-label="Helpy" width="104" height="61">'
            '<path fill="#7925c7" d="M7 43C6 27 17 12 32 10C45 7 50 18 63 16C77 15 84 8 99 12'
            'C115 14 125 27 124 43C122 60 111 66 98 65C81 65 77 58 64 59C49 60 46 68 31 65C17 64 8 57 7 43Z"/>'
            '<g fill="none" stroke="white" stroke-width="4.5" stroke-linecap="round">'
            '<path d="M40 25L29 51M101 25L90 51"/><g transform="translate(65 38)">'
            f'<g class="helpy-trail trail-one"><path d="{star}"/></g>'
            f'<g class="helpy-trail trail-two"><path d="{star}"/></g>'
            f'<g class="helpy-star"><path d="{star}"/></g></g></g></svg>')


CHAT_CSS = '''<style>
.helpy-qwen-chat {background:#191a29;color:#f1f1f7;border-radius:20px;box-shadow:0 8px 30px #00000030;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;}
.helpy-qwen-chat .widget-html {color:#f1f1f7;}
.helpy-qwen-chat textarea {background:#272838!important;color:#eeeef5!important;border:1px solid #424255!important;border-radius:14px!important;padding:12px!important;}
.helpy-qwen-chat .widget-button {border:1px solid #49485e;border-radius:10px;background:#242535;color:#ddd9ee;min-height:36px;box-shadow:none;}
.helpy-qwen-chat .widget-button.mod-primary {background:#8b35e8;color:white;border-color:#8b35e8;}
.helpy-qwen-chat .widget-button:disabled {opacity:.55;}
.helpy-qwen-chat .widget-label,.helpy-qwen-chat label {color:#ddd9ee!important;}
.helpy-qwen-chat select {background:#303143!important;color:#f0edf8!important;border:1px solid #4b4a61!important;border-radius:8px;padding:5px;}
.helpy-qwen-chat textarea::placeholder {color:#aaa7bc!important;}
.helpy-qwen-chat textarea:disabled {opacity:1!important;}
.helpy-qwen-chat .widget-button:hover:not(:disabled) {background:#353248;border-color:#81609d;}
.helpy-qwen-chat .widget-button.mod-primary:hover:not(:disabled) {background:#a14aef;}
.helpy-qwen-chat .widget-button:focus-visible,.helpy-qwen-chat textarea:focus-visible {outline:2px solid #b793e5!important;outline-offset:2px;}
.helpy-qwen-chat .helpy-menu-anchor {position:relative;overflow:visible!important;}
.helpy-qwen-chat .helpy-level-menu {position:absolute!important;bottom:44px;right:0;z-index:50;background:#272737;border:1px solid #555169;border-radius:15px;padding:10px;box-shadow:0 12px 32px #0006;width:320px!important;max-width:82vw;}
.helpy-qwen-chat .helpy-level-menu .widget-button {text-align:left;border:0;background:transparent;min-height:38px;padding-left:12px;}
.helpy-qwen-chat .helpy-level-menu .helpy-selected-level {background:#433255!important;color:#f4e8ff!important;}
.helpy-qwen-chat .widget-accordion .p-Collapse-contents,.helpy-qwen-chat .widget-accordion .lm-Collapse-contents {background:#242536;border-color:#39394d;}
.helpy-qwen-chat .helpy-badge {filter:drop-shadow(0 2px 5px #5f189433);}
.helpy-qwen-chat .widget-accordion .p-Accordion-header,.helpy-qwen-chat .widget-accordion .lm-AccordionPanel-title {background:#242536;color:#e3ddf0;}
.helpy-qwen-chat .helpy-badge {width:72px;height:44px;vertical-align:middle;overflow:visible;}
.helpy-qwen-chat .helpy-thinking {width:110px;height:64px;}
.helpy-qwen-chat .helpy-star,.helpy-qwen-chat .helpy-trail {transform-box:fill-box;transform-origin:center;}
.helpy-qwen-chat .helpy-trail {opacity:0;}
.helpy-qwen-chat .helpy-thinking .helpy-star {animation:helpy-star-motion 1.8s linear infinite;}
.helpy-qwen-chat .helpy-thinking .trail-one {animation:helpy-trail-one 1.8s linear infinite;}
.helpy-qwen-chat .helpy-thinking .trail-two {animation:helpy-trail-two 1.8s linear infinite;}
@keyframes helpy-star-motion {0% {transform:translate(-10px,-7px) rotate(0deg);}25% {transform:translate(9px,-4px) rotate(90deg);}50% {transform:translate(11px,8px) rotate(180deg);}75% {transform:translate(-8px,5px) rotate(270deg);}100% {transform:translate(-10px,-7px) rotate(360deg);}}
@keyframes helpy-trail-one {0%,100% {transform:translate(-13px,-10px) rotate(-45deg);opacity:.18;}25% {transform:translate(4px,-7px) rotate(45deg);opacity:.22;}50% {transform:translate(13px,4px) rotate(135deg);opacity:.18;}75% {transform:translate(-3px,9px) rotate(225deg);opacity:.22;}}
@keyframes helpy-trail-two {0%,100% {transform:translate(-11px,-13px) rotate(-90deg);opacity:.09;}25% {transform:translate(-2px,-8px) rotate(0deg);opacity:.12;}50% {transform:translate(14px,-1px) rotate(90deg);opacity:.09;}75% {transform:translate(3px,11px) rotate(180deg);opacity:.12;}}
@media (prefers-reduced-motion:reduce) {.helpy-qwen-chat .helpy-star,.helpy-qwen-chat .helpy-trail {animation:none!important;}.helpy-qwen-chat .helpy-trail {opacity:0!important;}}
</style>'''


class NotebookChat:
    def __init__(self, session):
        import ipywidgets as w
        self.w, self.session = w, session
        self.busy, self.turns, self.turn_details = False, [], {}
        self.last_record = None
        self.transcript_html = ''
        self.status = w.HTML('<span style="font-size:12px;color:#a6a9bd">Ready when you are.</span>')
        self.waiting = w.HTML(layout=w.Layout(display='none'))
        self.transcript = w.VBox(layout=w.Layout(width='100%', min_height='340px',max_height='620px',overflow='auto'))
        self.message = w.Textarea(placeholder='Ask a question or follow up...', layout=w.Layout(width='100%', height='82px'))
        self.level = w.Dropdown(options=['intermediate','beginner','advanced'], description='Explain at:', layout=w.Layout(width='280px'))
        self.revision = w.Checkbox(value=False, description='Evidence Ledger Revision', indent=False, layout=w.Layout(width='290px'))
        self.revision.disabled = not self._revision_available()
        self.send = w.Button(description='Send', button_style='primary', icon='paper-plane', layout=w.Layout(width='100px'))
        self.reset_button = w.Button(description='Reset', icon='refresh', tooltip='Clear conversation and session context')
        self.inspect_button = w.ToggleButton(description='Inspection', icon='search', value=False)
        self.inspect_button.observe(self._toggle_inspection, names='value')
        self.close_inspection = w.Button(description='Close', icon='times', layout=w.Layout(width='80px'))
        self.close_inspection.on_click(lambda _: setattr(self.inspect_button,'value',False))
        self.explanation = self._read_only('Select an assistant message to inspect.',150)
        self.raw_answer = self._read_only('No generated answer yet.',180)
        self.evidence = self._read_only('No tool execution yet.',240)
        self.performance = w.HTML('No response selected.')
        self.level_menu_button = w.ToggleButton(description='Intermediate',icon='chevron-down',value=False,layout=w.Layout(width='180px'))
        self.level_buttons = {}
        for value in ('beginner','intermediate','advanced'):
            button = w.Button(description=value.title(),layout=w.Layout(width='100%'))
            button.on_click(lambda _,selected=value:self._choose_level(selected))
            self.level_buttons[value] = button
        self.level_menu = w.VBox(
            list(self.level_buttons.values()) + [
                w.HTML('<hr style="border:0;border-top:1px solid #555169;margin:8px 2px">'),
                self.revision,
                w.HTML('<small style="color:#a6a9bd;padding-left:4px">Optional answer review. Uses the same model and remaining six-call budget; correction is not guaranteed.</small>')],
            layout=w.Layout(display='none'))
        self.level_menu.add_class('helpy-level-menu')
        self.level_menu_button.observe(self._toggle_level_menu,names='value')
        self.level.observe(self._level_changed,names='value')
        self.level_menu_anchor = w.VBox([self.level_menu_button,self.level_menu],layout=w.Layout(width='180px'))
        self.level_menu_anchor.add_class('helpy-menu-anchor')
        self._level_changed({'new':self.level.value})
        self.inspection_sections = w.Accordion(children=[self.explanation,self.raw_answer,self.evidence,self.performance],selected_index=None)
        for i,title in enumerate(['Explanation','Original response','Tool execution','Performance']):
            self.inspection_sections.set_title(i,title)
        self.inspection = w.VBox([w.HBox([w.HTML('<strong style="font-size:20px">Inspection</strong>'),self.close_inspection],layout=w.Layout(justify_content='space-between')),self.inspection_sections],layout=w.Layout(display='none',width='330px',max_width='100%',padding='18px',border='1px solid #39394d',flex='0 1 330px'))
        title = w.HTML('<div style="display:flex;align-items:center;gap:10px">'+helpy_badge()+'<div><div style="font-size:24px;font-weight:750">Helpy</div><div style="color:#a6a9bd;font-size:12px">Educational assistant</div></div></div>')
        badge = w.HTML('<span style="background:#303044;color:#d4c3ec;border-radius:20px;padding:7px 12px;font-size:12px;white-space:nowrap">Qwen3 · Local</span>')
        header = w.HBox([title,w.HBox([badge,self.inspect_button,self.reset_button],layout=w.Layout(align_items='center',flex_flow='row wrap'))],layout=w.Layout(justify_content='space-between',align_items='center',flex_flow='row wrap',width='100%',padding='0 0 14px'))
        self.character_count = w.HTML('<span style="color:#a6a9bd;font-size:11px">0 / 1,200</span>')
        self.message.observe(self._count,names='value')
        footer = w.HTML('<div style="text-align:center;font-size:11px;color:#a6a9bd">Helpy can make mistakes. Check important answers. Do not share sensitive information.</div>')
        composer_actions = w.HBox([self.level_menu_anchor,self.send],layout=w.Layout(flex_flow='row wrap',overflow='visible'))
        composer = w.VBox([self.message,w.HBox([self.character_count,composer_actions],layout=w.Layout(justify_content='space-between',overflow='visible')),footer],layout=w.Layout(width='100%',padding='14px 0 0',overflow='visible'))
        main = w.VBox([self.transcript,self.waiting,self.status,composer],layout=w.Layout(flex='1 1 380px',min_width='280px',width='100%'))
        content = w.HBox([main,self.inspection],layout=w.Layout(width='100%',flex_flow='row wrap',align_items='flex-start'))
        self.panel = w.VBox([w.HTML(CHAT_CSS),header,content],layout=w.Layout(width='100%',max_width='1200px',padding='22px',border='1px solid #39394d'))
        self.panel.add_class('helpy-qwen-chat')
        self.send.on_click(self._send)
        self.reset_button.on_click(self._reset)
        self._render()

    def _read_only(self,text,height):
        return self.w.Textarea(value=text,disabled=True,layout=self.w.Layout(width='100%',height=f'{height}px'))

    @staticmethod
    def _safe(value):
        return html.escape(str(value),quote=True)

    def _revision_available(self):
        return all((self.session.revision,self.session.generator,self.session.formatter))

    @staticmethod
    def _answer_sections(raw):
        match = re.fullmatch(r'\s*<reasoning>(.*?)</reasoning>\s*<response>(.*?)</response>\s*',raw,re.S)
        if match:
            return html.unescape(match.group(2)).strip(),html.unescape(match.group(1)).strip()
        match = re.fullmatch(r'\s*<response>(.*?)</response>\s*',raw,re.S)
        if match:
            return html.unescape(match.group(1)).strip(),''
        if not any(tag in raw for tag in ('<reasoning','<response','</reasoning','</response')):
            return raw,''
        return 'The response format could not be displayed. Open Inspection to inspect the original answer.',''

    def _count(self,change):
        count=len(change['new']);color='#f58da3' if count>1200 else '#a6a9bd'
        self.character_count.value=f'<span style="color:{color};font-size:11px">{count:,} / 1,200</span>'

    def _toggle_level_menu(self,change):
        self.level_menu.layout.display = 'flex' if change['new'] else 'none'

    def _level_changed(self,change):
        self.level_menu_button.description = change['new'].title()
        for value,button in self.level_buttons.items():
            selected = value == change['new']
            button.icon = 'check' if selected else ''
            if selected:button.add_class('helpy-selected-level')
            else:button.remove_class('helpy-selected-level')

    def _choose_level(self,value):
        if self.busy:return
        self.level.value = value
        self.level_menu_button.value = False

    def _toggle_inspection(self,change):
        self.inspection.layout.display='flex' if change['new'] else 'none'

    def _inspect(self,index):
        raw=self.turns[index][1];_,reason=self._answer_sections(raw);record=self.turn_details.get(index)
        self.explanation.value=reason or 'No separate explanation was provided.'
        self.raw_answer.value=raw
        self.evidence.value=json.dumps(record,ensure_ascii=False,indent=2) if record else 'No structured trace retained for this earlier turn.'
        if record:
            self.performance.value=(f'<p><strong>Latency:</strong> {record["latency_s"]:.2f} s</p><p><strong>Model calls:</strong> {record["model_calls"]} / 6</p><p><strong>Operational status:</strong> {self._safe(record.get("operational_failure") or "Completed")}</p><small>Operational completion does not establish answer correctness.</small>')
        else:
            self.performance.value='No measurements retained for this earlier turn.'
        self.inspect_button.value=True

    def _render(self):
        if not self.turns:
            self.transcript_html='<div style="padding:50px 12px;text-align:center"><div style="font-size:24px;font-weight:650;color:#f1eef9">What would you like to understand?</div><p style="color:#a6a9bd">Explore a concept, solve a problem, or ask a follow-up.</p></div>'
            self.transcript.children=(self.w.HTML(self.transcript_html),)
            return
        rows=[];markup=[]
        for index,(role,text) in enumerate(self.turns):
            assistant=role=='Helpy';answer=self._answer_sections(text)[0] if assistant else text
            if assistant:
                card=('<div style="margin:20px 4px 24px;display:flex;gap:10px;align-items:flex-start">'
                      f'<div style="flex:none">{helpy_badge()}</div>'
                      '<div style="min-width:0;padding-top:10px;color:#eeedf5;white-space:pre-wrap;'
                      'overflow-wrap:anywhere;line-height:1.8;font-size:14px">'
                      f'{self._safe(answer)}</div></div>')
            else:
                card=('<div style="display:flex;justify-content:flex-end;margin:20px 6px 18px">'
                      '<div style="max-width:84%;padding:15px 20px;background:#513078;'
                      'border-radius:20px 20px 5px 20px;color:#f5efff;white-space:pre-wrap;'
                      'overflow-wrap:anywhere;line-height:1.75;font-size:14px">'
                      f'{self._safe(answer)}</div></div>')
            markup.append(card);children=[self.w.HTML(card)]
            rows.append(self.w.VBox(children,layout=self.w.Layout(width='100%')))
        self.transcript_html=''.join(markup);self.transcript.children=tuple(rows)

    def _controls(self,busy):
        self.busy=busy;self.send.description='Working...' if busy else 'Send'
        for control in (self.send,self.reset_button,self.message,self.level):control.disabled=busy
        self.level_menu_button.disabled = busy
        for button in self.level_buttons.values():button.disabled = busy
        if busy:self.level_menu_button.value = False
        self.revision.disabled=busy or not self._revision_available()
        self.waiting.value=('<div role="status" aria-live="polite" style="display:flex;align-items:center;gap:14px;padding:14px 0">'+helpy_badge(True)+'<span style="color:#c4b2e1">Helpy is working...</span></div>') if busy else ''
        self.waiting.layout.display='block' if busy else 'none'

    def _send(self,_):
        if self.busy:return
        message=self.message.value.strip()
        if not message or len(message)>1200:
            self.status.value='Enter a question between 1 and 1,200 characters.';return
        self.message.value = ''  # Clear accepted input before model execution begins.
        self._controls(True);self.status.value='';self.turns.append(('You',message));self._render()
        try:
            record=self.session.ask(message,mode='Solve',level=self.level.value,use_revision=self.revision.value)
            self.last_record=record;self.turns.append(('Helpy',record['answer']));base=record['base']
            evidence={'model_calls':record['model_calls'],'latency_s':record['latency_s'],'answer_sha256':record['answer_sha256'],'operational_failure':base.get('failure'),'trace':base.get('trace',[]),'revision':record.get('revision')}
            self.turn_details[len(self.turns)-1]=evidence
            was_open=self.inspect_button.value;self._inspect(len(self.turns)-1);self.inspect_button.value=was_open
            self._render()
            self.status.value=('Response returned with an operational failure. Open Inspection.' if base.get('failure') else '<span style="color:#a6a9bd;font-size:12px">Response ready.</span>')
        except Exception as error:
            self.last_record=None;self.explanation.value='No explanation returned for this attempt.'
            self.raw_answer.value='No answer returned for this attempt.'
            self.evidence.value='No successful record for this attempt. '+str(error)
            self.performance.value='Attempt failed; no completion metrics available.'
            self.status.value=self._safe(type(error).__name__+': '+str(error))
        finally:self._controls(False)

    def _reset(self,_):
        if self.busy:return
        self.session.reset()
        # Clear supplementary live dialogue only; assessed files remain untouched.
        if isinstance(getattr(self.session,'records',None),list):self.session.records.clear()
        self.turns.clear();self.turn_details.clear();self.last_record=None;self.message.value=''
        self.explanation.value='No response selected.';self.evidence.value='No tools executed in this new conversation.'
        self.raw_answer.value='No generated answer in this new conversation.';self.performance.value='No response selected.'
        self.inspect_button.value=False;self.level_menu_button.value=False;self.inspection_sections.selected_index=None;self._controls(False)
        self.status.value='<span style="font-size:12px;color:#a6a9bd">Conversation cleared. Ready when you are.</span>';self._render()


def launch_qwen_chat(namespace):
    required=('fine_tuned_model','tokenizer','part2_agent','HelpySession')
    if namespace.get('EXECUTION_MODE')=='REPORT' or any(namespace.get(name) is None for name in required):
        print('Chat is not initialized. Select INFERENCE and run the existing checkpoint-loading and Part 2 agent cells first. No training is needed.');return None
    try:import ipywidgets
    except ImportError:
        print('Install the optional UI dependency with: %pip install ipywidgets==8.1.8\nThen rerun this cell.');return None
    previous=namespace.get('qwen_chat')
    if previous is not None and previous.busy:
        print('A response is still running. Wait before rebuilding the chat interface.');return previous
    for name in ('conversation_panel','qwen_chat'):
        old=namespace.get(name)
        if old is not None:
            panel=getattr(old,'panel',old)
            if hasattr(panel,'close'):panel.close()
    session=namespace.get('session')
    if session is None or session.agent is not namespace['part2_agent']:
        session=namespace['HelpySession'](namespace['part2_agent'],namespace.get('revise_with_evidence'),namespace.get('agent_generator'),namespace.get('format_helpy'));namespace['session']=session
    chat=NotebookChat(session)
    if previous is not None and previous.session is session:
        chat.turns=list(previous.turns);chat.turn_details=dict(getattr(previous,'turn_details',{}));chat.last_record=previous.last_record;chat._render()
        chat.level.value = previous.level.value
        chat.revision.value = previous.revision.value if chat._revision_available() else False
    from IPython.display import display
    display(chat.panel)
    return chat
