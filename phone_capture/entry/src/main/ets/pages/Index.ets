import { captureSession } from '../CaptureSession';

@Entry
@Component
struct Index {
  @State state: string = 'ready';
  private refresh: number = -1;

  aboutToAppear(): void {
    this.refresh = setInterval(() => { this.state = captureSession.state(); }, 300);
  }

  aboutToDisappear(): void {
    if (this.refresh >= 0) clearInterval(this.refresh);
  }

  private help(): string {
    if (this.state === 'active') return '采集已启用。电脑将继续打开鸿蒙星空。';
    if (this.state === 'permission') return '请在系统提示中确认屏幕采集。';
    if (this.state === 'preparing') return '正在启用后台录屏。';
    if (this.state === 'ready') return '电脑种植开启防烧屏兼容模式后，点击下方按钮并确认系统授权。';
    return '采集已停止。请在电脑暂停后重新启动种植。';
  }

  build() {
    Scroll() {
      Column({ space: 20 }) {
        Text('星空采集助手').fontSize(32).fontWeight(FontWeight.Bold).fontColor('#172E44')
        Column({ space: 16 }) {
          Text(this.help()).fontSize(18).fontColor('#172E44').width('100%')
          Text('采集仅响应电脑发来的取图请求，不保存录屏文件，不使用麦克风。')
            .fontSize(14).fontColor('#455F74').width('100%')
          if (this.state === 'ready') {
            Button('授权屏幕采集').width('100%').height(50).backgroundColor('#0968B1')
              .onClick(() => { captureSession.start(); this.state = captureSession.state(); })
          }
          if (this.state === 'active' || this.state === 'preparing' || this.state === 'permission') {
            Button('停止采集').width('100%').height(50).backgroundColor('#315A7B')
              .onClick(() => { captureSession.stop(); this.state = captureSession.state(); })
          }
        }.width('100%').alignItems(HorizontalAlign.Start).padding(22).borderRadius(24)
          .backgroundColor('#F6FAFF').border({ width: 1, color: '#DAE7F2' })
      }.width('100%').alignItems(HorizontalAlign.Start).padding({ top: 47, left: 24, right: 24, bottom: 24 })
    }.width('100%').height('100%').backgroundColor('#E9F2F8')
  }
}
