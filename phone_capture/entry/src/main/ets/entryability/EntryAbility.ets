import { UIAbility, Want, AbilityConstant } from '@kit.AbilityKit';
import { window } from '@kit.ArkUI';
import { captureSession } from '../CaptureSession';

export default class EntryAbility extends UIAbility {
  onCreate(want: Want, params: AbilityConstant.LaunchParam): void {
    captureSession.listen(this.context, String(want.parameters?.['token'] ?? ''),
      String(want.parameters?.['size'] ?? ''), String(want.parameters?.['ids'] ?? '')).catch(() => {});
  }

  onWindowStageCreate(stage: window.WindowStage): void {
    stage.loadContent('pages/Index').catch(() => {});
  }

  onDestroy(): void {
    captureSession.stop();
  }
}
