import { common, wantAgent } from '@kit.AbilityKit';
import { backgroundTaskManager } from '@kit.BackgroundTasksKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { util } from '@kit.ArkTS';
import { socket } from '@kit.NetworkKit';
import nativeCapture from 'libstarcapture.so';

export const SESSION_PORT: number = 18767;
const SESSION_TIMEOUT_MS: number = 120000;

export class CaptureSession {
  private server?: socket.TCPSocketServer;
  private clientCount: number = 0;
  private busy: boolean = false;
  private lastContact: number = 0;
  private watchdog: number = -1;
  private keepAliveId: number = -1;
  private initialState: string = 'ready';
  private token: string = '';
  private width: number = 0;
  private height: number = 0;
  private ids: number[] = [];
  private context?: common.UIAbilityContext;

  async listen(context: common.UIAbilityContext, token: string, size: string, ids: string): Promise<void> {
    const shape = /^(\d{3,4})x(\d{3,4})$/.exec(size);
    if (this.server || !/^[a-f0-9]{48}$/.test(token) || !shape || !/^(\d+(,\d+)*|-)$/.test(ids)) return;
    this.context = context;
    this.token = token;
    this.width = Number(shape[1]);
    this.height = Number(shape[2]);
    this.ids = ids !== '-' ? ids.split(',').map((value: string): number => Number(value)) : [];
    this.lastContact = Date.now();
    const server = socket.constructTCPSocketServerInstance();
    this.server = server;
    server.on('connect', (client: socket.TCPSocketConnection) => this.accept(client));
    try {
      await server.listen({ address: '127.0.0.1', port: SESSION_PORT, family: 1 });
      this.watchdog = setInterval(() => {
        const state = nativeCapture.status();
        if (Date.now() - this.lastContact > SESSION_TIMEOUT_MS ||
          state === 'stopped' || state === 'denied' || state === 'error') {
          this.stopBackground();
          if (state !== 'stopped' && state !== 'denied' && state !== 'error') this.stop();
        }
      }, 1000);
    } catch (error) {
      this.initialState = 'listen_error';
    }
  }

  state(): string {
    const state = nativeCapture.status();
    if (this.initialState !== 'ready') return this.initialState;
    if (state === 'active' && this.keepAliveId < 0) return 'preparing';
    return state;
  }

  start(): void {
    if (!this.server || Date.now() - this.lastContact > SESSION_TIMEOUT_MS || this.state() !== 'ready') return;
    if (!nativeCapture.start(this.width, this.height, this.ids)) {
      this.initialState = 'error';
      return;
    }
    this.startBackground();
  }

  private async startBackground(): Promise<void> {
    const context = this.context;
    if (!context) return;
    try {
      for (let attempt = 0; attempt < 355; attempt++) {
        const state = nativeCapture.status();
        if (state === 'active') break;
        if (state !== 'permission') return;
        await this.delay(250);
      }
      if (nativeCapture.status() !== 'active') return;
      const agent = await wantAgent.getWantAgent({ wants: [{
        bundleName: context.abilityInfo.bundleName, abilityName: context.abilityInfo.name
      }], operationType: wantAgent.OperationType.START_ABILITY, requestCode: 1 });
      const request = new backgroundTaskManager.ContinuousTaskRequest();
      request.backgroundTaskModes = [backgroundTaskManager.BackgroundTaskMode.MODE_AV_PLAYBACK_AND_RECORD];
      request.backgroundTaskSubmodes = [backgroundTaskManager.BackgroundTaskSubmode.SUBMODE_SCREEN_RECORD_NORMAL_NOTIFICATION];
      request.wantAgent = agent;
      const result = await backgroundTaskManager.startBackgroundRunning(context, request);
      this.keepAliveId = result.continuousTaskId ?? -1;
      if (this.keepAliveId < 0) {
        this.initialState = 'background_error';
        nativeCapture.stop();
        return;
      }
      if (nativeCapture.status() !== 'active') this.stopBackground();
    } catch (error) {
      this.initialState = `background_error_${(error as BusinessError).code}`;
      nativeCapture.stop();
    }
  }

  stop(): void {
    this.initialState = 'stopped';
    if (this.watchdog >= 0) clearInterval(this.watchdog);
    nativeCapture.stop();
    this.stopBackground();
  }

  private stopBackground(): void {
    if (this.context && this.keepAliveId >= 0) {
      const taskId = this.keepAliveId;
      this.keepAliveId = -1;
      backgroundTaskManager.stopBackgroundRunning(this.context, taskId).catch(() => {});
    }
  }

  private delay(ms: number): Promise<void> {
    return new Promise<void>((resolve) => { setTimeout(() => resolve(), ms); });
  }

  private accept(client: socket.TCPSocketConnection): void {
    if (this.clientCount >= 8) { client.close().catch(() => {}); return; }
    this.clientCount++;
    let request = '';
    let released = false;
    let processed = false;
    const release = (): void => {
      if (released) return;
      released = true;
      this.clientCount--;
      clearTimeout(timer);
    };
    const timer = setTimeout(() => { release(); client.close().catch(() => {}); }, 10000);
    client.on('close', release);
    client.on('error', () => { release(); client.close().catch(() => {}); });
    client.on('message', (message: socket.SocketMessageInfo) => {
      if (processed || released) return;
      const decoder = util.TextDecoder.create('utf-8');
      if (request.length + message.message.byteLength > 128) {
        release(); client.close().catch(() => {}); return;
      }
      request += decoder.decodeToString(new Uint8Array(message.message));
      const newline = request.indexOf('\n');
      if (newline < 0) return;
      processed = true;
      this.respond(client, request.slice(0, newline)).catch(() => {}).finally(() => {
        release(); client.close().catch(() => {});
      });
    });
  }

  private async respond(client: socket.TCPSocketConnection, request: string): Promise<void> {
    const parts = request.split(' ');
    if (parts.length !== 2 || parts[0] !== this.token) return;
    const operation = parts[1];
    this.lastContact = Date.now();
    if (operation === 'status') {
      await client.send({ data: `${this.state()}\n` });
    } else if (operation === 'stop') {
      this.stop();
      await client.send({ data: 'stopped\n' });
    } else if (operation === 'frame') {
      if (this.busy || this.state() !== 'active' || !nativeCapture.requestFrame()) {
        await client.send({ data: 'unavailable\n' });
        return;
      }
      this.busy = true;
      try {
        for (let attempt = 0; attempt < 60 && this.state() === 'active'; attempt++) {
          const frame = nativeCapture.readFrame();
          if (frame.byteLength > 0) {
            await client.send({ data: `jpeg ${frame.byteLength}\n` });
            await client.send({ data: frame });
            return;
          }
          await this.delay(70);
        }
        await client.send({ data: 'no_fresh_frame\n' });
      } finally {
        this.busy = false;
      }
    }
  }
}

export const captureSession: CaptureSession = new CaptureSession();
