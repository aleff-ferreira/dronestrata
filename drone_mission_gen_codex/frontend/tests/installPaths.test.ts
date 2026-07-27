import { describe, expect, it } from "vitest";
import {
  looksLikeWindowsMtpPath,
  normalizeInstallRootInput,
  windowsDrivePathToWslPath
} from "../src/installPaths";

describe("DJI Fly install path helpers", () => {
  it("detects Windows Explorer Android MTP waypoint paths", () => {
    expect(looksLikeWindowsMtpPath("This PC\\Operator's phone\\Internal storage\\Android\\data\\dji.go.v5\\files\\waypoint")).toBe(true);
    expect(looksLikeWindowsMtpPath("This PC\\Mini RC\\Internal storage\\Android\\data\\dji.go.v5\\files\\waypoint")).toBe(true);
  });

  it("does not treat real server-visible paths as MTP", () => {
    expect(looksLikeWindowsMtpPath("/mnt/c/Users/User/Documents/DroneStrata/phone_waypoint/waypoint")).toBe(false);
    expect(looksLikeWindowsMtpPath("C:\\Users\\User\\Documents\\DroneStrata\\phone_waypoint\\waypoint")).toBe(false);
  });

  it("converts normal Windows drive paths to WSL mount paths", () => {
    expect(windowsDrivePathToWslPath("C:\\Users\\User\\Documents\\DroneStrata\\phone_waypoint\\waypoint"))
      .toBe("/mnt/c/Users/User/Documents/DroneStrata/phone_waypoint/waypoint");
    expect(normalizeInstallRootInput("D:\\DJI\\waypoint")).toBe("/mnt/d/DJI/waypoint");
  });
});
